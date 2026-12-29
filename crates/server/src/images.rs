//! Single-slot image child. The owned permit follows blocking work on disconnect.
use crate::http::Access;
use bytes::Bytes;
use http_body_util::{BodyExt, Full, Limited};
use hyper::{body::Incoming, Request, Response};
use image_flow::images::{parse, ImageStageCache, Manifest};
use oxe_core::lazy_multimodal::{LazyCompanionPool, State};
use serde_json::{json, Value};
use std::{convert::Infallible, sync::Arc};
use tokio::sync::Semaphore;

use std::sync::atomic::{AtomicBool, Ordering};
struct Cancel(Arc<AtomicBool>);
impl Drop for Cancel {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}
struct Service {
    decisions: crate::decision::DecisionLog,
    loopback: bool,
    stopping: tokio::sync::watch::Sender<bool>,
    access: Access,
    models: Vec<(String, &'static str)>,
    manifest: Manifest,
    cache: LazyCompanionPool<Companion, ()>,
    slot: Arc<Semaphore>,
}

#[derive(Default)]
struct Companion(ImageStageCache);

impl Drop for Companion {
    fn drop(&mut self) {
        self.0.evict_all();
    }
}
use http_body_util::{combinators::UnsyncBoxBody, StreamBody};
use image_flow::images::ImageEvent;
use std::sync::Mutex;
use tokio::sync::{mpsc, OwnedSemaphorePermit};
type Reply = Response<UnsyncBoxBody<Bytes, Infallible>>;

#[derive(Default)]
struct Pending {
    progress: Option<ImageEvent>,
    preview: Option<ImageEvent>,
    terminal: Option<ImageEvent>,
}
struct Events {
    pending: Arc<Mutex<Pending>>,
    wake: mpsc::Receiver<()>,
}
fn events() -> (impl Fn(ImageEvent) + Send + Sync, Events) {
    let pending = Arc::new(Mutex::new(Pending::default()));
    let queue = pending.clone();
    let (tx, wake) = mpsc::channel(1);
    (
        move |event| {
            let mut q = queue.lock().unwrap();
            match event {
                ImageEvent::Stage(_) | ImageEvent::Step { .. } => q.progress = Some(event),
                ImageEvent::Preview { .. } => q.preview = Some(event),
                _ => q.terminal = Some(event),
            }
            let _ = tx.try_send(());
        },
        Events { pending, wake },
    )
}
impl Events {
    async fn next(&mut self) -> ImageEvent {
        loop {
            {
                let mut q = self.pending.lock().unwrap();
                if let Some(event) = q
                    .progress
                    .take()
                    .or_else(|| q.preview.take())
                    .or_else(|| q.terminal.take())
                {
                    return event;
                }
            }
            if self.wake.recv().await.is_none() {
                return ImageEvent::Failed("image worker stopped".into());
            }
        }
    }
}
fn event_bytes(event: ImageEvent, edit: bool) -> Bytes {
    use base64::{engine::general_purpose::STANDARD, Engine};
    let prefix = if edit {
        "image_edit"
    } else {
        "image_generation"
    };
    let data = match event {
        ImageEvent::Stage(stage) => json!({"type":"oxe.image.progress","stage":stage}),
        ImageEvent::Step { current, total } => {
            json!({"type":"oxe.image.progress","stage":"denoising","current":current,"total":total})
        }
        ImageEvent::Preview { index, png } => {
            json!({"type":format!("{prefix}.partial_image"),"partial_image_index":index,"b64_json":STANDARD.encode(png),"output_format":"png"})
        }
        ImageEvent::Completed(mut v) => {
            v["type"] = json!(format!("{prefix}.completed"));
            v["output_format"] = v["oxe"]["output_format"].clone();
            v["size"] = json!(format!("{}x{}", v["oxe"]["width"], v["oxe"]["height"]));
            v
        }
        ImageEvent::Failed(message) => json!({"type":"error","error":{"message":message}}),
    };

    let mut out = format!("event: {}\ndata: ", data["type"].as_str().unwrap()).into_bytes();
    serde_json::to_writer(&mut out, &data).unwrap();
    out.extend_from_slice(b"\n\n");
    Bytes::from(out)
}
fn streaming(
    events: Events,
    edit: bool,
    guard: Cancel,
    slot: Arc<OwnedSemaphorePermit>,
    stop: tokio::sync::watch::Receiver<bool>,
) -> Reply {
    const KEEPALIVE: std::time::Duration = std::time::Duration::from_secs(15);
    let stream = futures_util::stream::unfold(
        (events, guard, slot, stop, false),
        move |(mut events, guard, slot, mut stop, done)| async move {
            if done {
                return None;
            }
            let event = tokio::select! {
                biased;
                _ = stop.wait_for(|stopping| *stopping) => {
                    guard.0.store(true, Ordering::Release);
                    Ok(ImageEvent::Failed("stopping".into()))
                }
                event = tokio::time::timeout(KEEPALIVE, events.next()) => event,
            };
            let (data, done) = match event {
                Ok(event) => {
                    let done = matches!(event, ImageEvent::Completed(_) | ImageEvent::Failed(_));
                    (event_bytes(event, edit), done)
                }
                Err(_) => (Bytes::from_static(b": keepalive\n\n"), false),
            };
            Some((
                Ok::<_, Infallible>(hyper::body::Frame::data(data)),
                (events, guard, slot, stop, done),
            ))
        },
    );
    Response::builder()
        .header("Content-Type", "text/event-stream")
        .header("Cache-Control", "no-cache")
        .body(StreamBody::new(stream).boxed_unsync())
        .unwrap()
}

fn response(status: u16, v: Value) -> Reply {
    Response::builder()
        .status(status)
        .header("Content-Type", "application/json")
        .body(Full::new(Bytes::from(v.to_string())).boxed_unsync())
        .unwrap()
}
fn error(status: u16, msg: &str) -> Reply {
    response(status, crate::api::error_json(status, msg))
}
impl Service {
    fn reclaim_idle(&self) {
        if oxe_supervisor::memory::image_headroom().unwrap_or(0) < 2 << 30 {
            self.cache.pressure();
        }
    }

    fn models_response(&self) -> Reply {
        let edit = matches!(self.manifest, Manifest::Ideogram { .. });
        let capabilities = image_flow::images::capabilities(edit, self.manifest.is_declarative());
        let data: Vec<_> = self
            .models
            .iter()
            .map(|(id, mode)| {
                json!({
                    "id":id, "base_id":self.models[0].0, "object":"model", "kind":"image", "created":0, "owned_by":"local",
                    "mode":mode, "supports_edit":edit, "capabilities":capabilities
                })
            })
            .collect();
        response(200, json!({"object":"list","data":data}))
    }

    async fn answer(self: Arc<Self>, req: Request<Incoming>) -> Reply {
        let path = req.uri().path();
        if let Err((status, msg)) = self
            .access
            .check(req.method().as_str(), path, req.headers())
        {
            return error(status, msg);
        }
        let preview = path == "/v1/images/prompt";
        let edit = match (req.method().as_str(), path) {
            ("GET", "/_control/v1/decisions") if !self.loopback => {
                return error(403, "loopback only");
            }
            ("GET", "/_control/v1/decisions") => {
                let (code, value) = self.decisions.query(req.uri(), req.headers());
                return response(code, value);
            }
            ("GET", "/health" | "/v1/health") => return response(200, json!({"status":"ok"})),
            ("GET", "/v1/models" | "/models") => return self.models_response(),
            ("POST", "/v1/images/prompt") => req.uri().query() == Some("edit=1"),
            ("POST", "/v1/images/generations") => false,
            ("POST", "/v1/images/edits") => true,
            _ => return error(404, "unknown image route"),
        };
        let Ok(slot) = self.slot.clone().try_acquire_owned() else {
            return error(429, "image worker busy");
        };
        let ct = req
            .headers()
            .get("content-type")
            .and_then(|s| s.to_str().ok())
            .unwrap_or("")
            .to_string();
        // The public supervisor strips client-supplied internal headers.
        let report = req
            .headers()
            .get("x-oxe-image-report")
            .and_then(|h| h.to_str().ok())
            .filter(|s| self.loopback && !self.access.keys.is_empty() && s.len() < 512)
            .map(str::to_owned);
        let mut stop = self.stopping.subscribe();
        if *stop.borrow() {
            return error(503, "stopping");
        }
        let limit = if report.is_some() {
            image_flow::images::PREPARED_LIMIT
        } else {
            32 << 20
        };
        let body = match upload(
            Limited::new(req.into_body(), limit).collect(),
            std::time::Duration::from_secs(30),
            &mut stop,
        )
        .await
        {
            Ok(body) => body,
            Err((status, message)) => return error(status, message),
        };
        let clock = oxe_core::receipt::RequestClock::start();
        let guard = Cancel(Arc::new(AtomicBool::new(false)));
        let cancel = guard.0.clone();
        let slot = Arc::new(slot);
        let worker_slot = slot.clone();
        let (ready, started) = tokio::sync::oneshot::channel();
        let work = tokio::task::spawn_blocking(move || {
            let _slot = worker_slot;
            let bytes = body.to_bytes();
            let parsed = if report.is_some() {
                image_flow::images::parse_prepared(&bytes, edit)
            } else {
                parse(&ct, &bytes, edit)
            };
            drop(bytes);
            let mut job = match parsed {
                Ok(j) => j,
                Err(e) => return error(400, &e),
            };
            let Some((_, mode)) = self.models.iter().find(|(id, _)| *id == job.model) else {
                return error(404, "unknown image model");
            };
            if let Err(e) = job.validate(&self.manifest, mode) {
                return error(400, &e);
            }
            if let Some(cfg) = job.oxe_mesh_cfg {
                match crate::mesh_dispatch::MeshDispatch::serving_cfg(cfg) {
                    Ok(hook) => job.guidance = Some(hook),
                    Err(e) => return error(503, &e.to_string()),
                }
            }
            if let Err(e) = job.local_only(&self.manifest) {
                return error(400, &e);
            }
            if let Some(raw) = report {
                job.accept_report(&raw)
            }
            if preview {
                let mut result = job.preview();
                job.settings(&mut result, &self.manifest, mode);
                return response(200, result);
            }
            let Ok(required) = job.required(&self.manifest, mode) else {
                return error(503, "image weights unavailable");
            };
            let Ok(working) = job.after_encoder(&self.manifest, mode) else {
                return error(503, "image weights unavailable");
            };
            let mut headroom = oxe_supervisor::memory::image_headroom();
            if !matches!(headroom, Ok(n) if n >= required)
                && self.cache.state() != oxe_core::lazy_multimodal::State::Resident
            {
                return match headroom {
                    Ok(available) => error(
                        503,
                        &format!(
                            "insufficient image memory: required {:.3} GiB ({required} bytes), available {:.3} GiB ({available} bytes)",
                            required as f64 / 1073741824.,
                            available as f64 / 1073741824.
                        ),
                    ),
                    Err(_) => error(503, "image memory headroom unavailable"),
                };
            }
            let mut cache = self.cache.acquire(|| Ok(Companion::default())).unwrap();
            let warm_fits = |cache: &ImageStageCache, free| {
                free >= working.saturating_add(256 << 20)
                    && cache.has_w8_prompt(&job, &self.manifest, mode)
            };
            if !matches!(headroom, Ok(n) if n >= required || warm_fits(&cache.0, n)) {
                self.cache.pressure();
                drop(cache);
                headroom = oxe_supervisor::memory::image_headroom();
                if !matches!(headroom, Ok(n) if n >= required) {
                    return match headroom {
                        Ok(available) => error(
                            503,
                            &format!(
                                "insufficient image memory: required {:.3} GiB ({required} bytes), available {:.3} GiB ({available} bytes)",
                                required as f64 / 1073741824.,
                                available as f64 / 1073741824.
                            ),
                        ),
                        Err(_) => error(503, "image memory headroom unavailable"),
                    };
                }
                cache = self.cache.acquire(|| Ok(Companion::default())).unwrap();
            }
            let Ok(available) = headroom else {
                return error(503, "image memory headroom unavailable");
            };
            let warm_only = available < required;
            if job.stream {
                let (send, events) = events();
                if ready.send(events).is_err() {
                    return error(503, "cancelled");
                }
                job.events = Some(Box::new(send));
            } else {
                drop(ready)
            }
            let result = cache.0.run_admitted(
                &job,
                &self.manifest,
                mode,
                &cancel,
                cache.0.http_surplus(available, working),
                warm_only,
            );
            match result {
                Ok(mut v) => {
                    crate::decision::attach(
                        clock,
                        &self.decisions,
                        &mut v,
                        &self.manifest,
                        job.shape_bucket(),
                        mode,
                    );
                    if let Some(send) = job.events {
                        let Value::Array(items) = v["data"].take() else {
                            return error(500, "invalid result");
                        };
                        // Keep the standard top-level image fields for a single output.
                        let mut items = items.into_iter();
                        let Some(mut completed) = items.next() else {
                            return error(500, "missing result");
                        };
                        completed["created_at"] = v["created"].take();
                        completed["oxe"] = v["oxe"].take();
                        if items.len() > 0 {
                            completed["additional_images"] = Value::Array(items.collect())
                        }
                        send(ImageEvent::Completed(completed));
                        response(200, Value::Null)
                    } else {
                        response(200, v)
                    }
                }
                Err(cause) => {
                    let message = format!("image inference failed: {cause}");
                    if let Some(send) = job.events {
                        send(ImageEvent::Failed(message.clone()))
                    }
                    eprintln!("image worker: {message}");
                    error(503, &message)
                }
            }
        });
        tokio::select! {
        result=started=>if let Ok(events)=result{return streaming(events,edit,guard,slot,stop)},
        _=stop.changed()=>guard.0.store(true,Ordering::Release)
        }
        await_job(work, guard, &mut stop).await
    }
}
pub fn serve(
    host: String,
    port: u16,
    mut access: Access,
    path: String,
    models: Vec<(String, &'static str)>,
) -> Result<(), String> {
    let manifest = Manifest::open(path.as_ref())?;
    for (i, (id, _)) in models.iter().enumerate() {
        if id.is_empty() || id.len() > 128 || models[..i].iter().any(|(other, _)| other == id) {
            return Err(format!("invalid or duplicate image model id {id:?}"));
        }
    }
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?
        .block_on(async move {
            let listener = tokio::net::TcpListener::bind((host.as_str(), port))
                .await
                .map_err(|e| e.to_string())?;
            access.port = listener.local_addr().map_err(|e| e.to_string())?.port();
            let mut term =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                    .map_err(|e| e.to_string())?;
            let state = Arc::new(Service {
                decisions: Default::default(),
                loopback: listener
                    .local_addr()
                    .map_err(|e| e.to_string())?
                    .ip()
                    .is_loopback(),
                stopping: tokio::sync::watch::channel(false).0,
                access,
                models,
                manifest,
                cache: LazyCompanionPool::new(crate::service::companion_ttl(
                    std::env::var("OXE_COMPANION_TTL_SECS").ok().as_deref(),
                )),
                slot: Arc::new(Semaphore::new(1)),
            });
            let mut reclaim = tokio::time::interval(std::time::Duration::from_secs(1));
            let mut connections = tokio::task::JoinSet::new();
            loop {
                let (stream, _) = tokio::select! {
                    biased;
                    _ = term.recv() => break,
                    _ = connections.join_next(), if !connections.is_empty() => continue,
                    _ = reclaim.tick() => {
                        if state.cache.state() == State::Resident {
                            let worker = state.clone();
                            tokio::task::spawn_blocking(move || worker.reclaim_idle());
                        }
                        continue;
                    }
                    accept = listener.accept() => accept.map_err(|e| e.to_string())?,
                };
                let _ = stream.set_nodelay(true);
                connections.spawn(serve_connection(stream, state.clone()));
            }
            drop(listener);
            state.stopping.send_replace(true);
            if tokio::time::timeout(std::time::Duration::from_secs(5), async {
                while connections.join_next().await.is_some() {}
            })
            .await
            .is_err()
            {
                connections.shutdown().await;
            }
            // A disconnected request still holds the slot in spawn_blocking.
            let _drained = state.slot.acquire().await;
            state.cache.pressure();
            Ok(())
        })
}

async fn serve_connection(
    stream: impl tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
    state: Arc<Service>,
) {
    let mut shutdown = state.stopping.subscribe();
    let svc = hyper::service::service_fn(move |req| {
        let state = state.clone();
        async move { Ok::<_, Infallible>(state.answer(req).await) }
    });
    let conn = hyper::server::conn::http1::Builder::new()
        .serve_connection(hyper_util::rt::TokioIo::new(stream), svc);
    tokio::pin!(conn);
    tokio::select! {
        _ = &mut conn => {}
        _ = async { let _ = shutdown.wait_for(|stopping| *stopping).await; } => {
            conn.as_mut().graceful_shutdown();
            let _ = conn.await;
        }
    }
}

async fn await_job(
    mut work: tokio::task::JoinHandle<Reply>,
    guard: Cancel,
    stop: &mut tokio::sync::watch::Receiver<bool>,
) -> Reply {
    let reply = tokio::select! {
        result = &mut work => result,
        _ = stop.changed() => {
            guard.0.store(true, Ordering::Release);
            work.await
        }
    }
    .unwrap_or_else(|_| error(500, "image worker failed"));
    drop(guard);
    reply
}

async fn upload<T, E>(
    body: impl std::future::Future<Output = Result<T, E>>,
    limit: std::time::Duration,
    stop: &mut tokio::sync::watch::Receiver<bool>,
) -> Result<T, (u16, &'static str)> {
    tokio::select! {
        _ = stop.changed() => Err((503, "stopping")),
        result = tokio::time::timeout(limit, body) => match result {
            Ok(Ok(body)) => Ok(body),
            Ok(Err(_)) => Err((413, "invalid or excessive body")),
            Err(_) => Err((408, "image upload timeout")),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(debug_assertions)]
    fn test_service() -> Arc<Service> {
        Arc::new(Service {
            decisions: Default::default(),
            loopback: true,
            stopping: tokio::sync::watch::channel(false).0,
            access: Access {
                port: 8080,
                extra_hosts: vec![],
                keys: vec![],
            },
            models: vec![("art:turbo".into(), "turbo")],
            manifest: Manifest::Test,
            cache: LazyCompanionPool::new(std::time::Duration::from_secs(5)),
            slot: Arc::new(Semaphore::new(1)),
        })
    }

    #[cfg(debug_assertions)]
    #[tokio::test]
    async fn shutdown_drains_active_http_upload() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::time::{timeout, Duration};

        let state = test_service();
        let (mut client, io) = tokio::io::duplex(8192);
        let server = tokio::spawn(serve_connection(io, state.clone()));
        client.write_all(
            b"POST /v1/images/generations HTTP/1.1\r\nHost: localhost:8080\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{",
        ).await.unwrap();
        timeout(Duration::from_secs(2), async {
            while state.slot.available_permits() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        state.stopping.send_replace(true);

        let mut reply = String::new();
        timeout(Duration::from_secs(2), client.read_to_string(&mut reply))
            .await
            .unwrap()
            .unwrap();
        assert!(reply.starts_with("HTTP/1.1 503"), "{reply}");
        assert!(reply.contains("stopping"), "{reply}");
        server.await.unwrap();
    }

    #[cfg(debug_assertions)]
    #[tokio::test]
    async fn progressive_http() {
        use base64::{engine::general_purpose::STANDARD, Engine};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        for edit in [false, true] {
            let (mut client, io) = tokio::io::duplex(8192);
            let server = tokio::spawn(serve_connection(io, test_service()));
            let mut body = json!({"model":"art:turbo","size":"256x256","steps":3,"prompt":"trees","stream":true});
            let (path, prefix) = if edit {
                let png = |mask: bool| {
                    let pixels = image::RgbaImage::from_fn(256, 256, |x, y| {
                        image::Rgba([6, 7, 8, if mask && x < 16 && y < 16 { 0 } else { 255 }])
                    });
                    let mut out = std::io::Cursor::new(Vec::new());
                    pixels.write_to(&mut out, image::ImageFormat::Png).unwrap();
                    STANDARD.encode(out.into_inner())
                };
                body["image"] = json!(png(false));
                body["mask"] = json!(png(true));
                ("edits", "image_edit")
            } else {
                ("generations", "image_generation")
            };
            let body = body.to_string();
            client.write_all(format!("POST /v1/images/{path} HTTP/1.1\r\nHost: localhost:8080\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).as_bytes()).await.unwrap();
            let mut reply = String::new();
            client.read_to_string(&mut reply).await.unwrap();
            server.await.unwrap();
            assert!(
                reply.starts_with("HTTP/1.1 200"),
                "{}",
                &reply[..reply.len().min(500)]
            );
            let events: Vec<Value> = reply
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .map(|s| serde_json::from_str(s).unwrap())
                .collect();
            assert_eq!(events.len(), 2);
            for (e, suffix) in events.iter().zip(["partial_image", "completed"]) {
                assert_eq!(e["type"], format!("{prefix}.{suffix}"));
                let bytes = STANDARD.decode(e["b64_json"].as_str().unwrap()).unwrap();
                let decoded = image::load_from_memory(&bytes).unwrap().into_rgb8();
                assert_eq!(decoded.dimensions(), (256, 256));
                if edit && suffix == "completed" {
                    assert_eq!(decoded.get_pixel(255, 255).0, [6, 7, 8]);
                }
            }
        }
    }
    #[test]
    fn sdk_hints_work_for_generations_and_multipart_edits() {
        use base64::{engine::general_purpose::STANDARD, Engine};
        let fields = json!({"model":"local","prompt":"trees","user":"client","quality":"hd","style":"vivid"});
        assert!(parse(
            "application/json",
            &serde_json::to_vec(&fields).unwrap(),
            false
        )
        .is_ok());

        let mut body = Vec::new();
        for (key, value) in fields.as_object().unwrap() {
            body.extend_from_slice(
                format!(
                    "--b\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{}\r\n",
                    value.as_str().unwrap()
                )
                .as_bytes(),
            );
        }
        body.extend_from_slice(b"--b\r\nContent-Disposition: form-data; name=\"image\"; filename=\"black.png\"\r\n\r\n");
        // 256x256 monochrome PNG.
        body.extend(STANDARD.decode("iVBORw0KGgoAAAANSUhEUgAAAQAAAAEAAQAAAAB0CZXLAAAAH0lEQVR4nO3BAQ0AAADCoPdPbQ43oAAAAAAAAAAAvg0hAAAB8Wch7gAAAABJRU5ErkJggg==").unwrap());
        body.extend_from_slice(b"\r\n--b--\r\n");
        assert!(parse("multipart/form-data; boundary=b", &body, true).is_ok());
    }

    #[test]
    fn image_options_name_unsupported_values_and_reject_unknown_fields() {
        for (key, value) in [
            ("quality", "bad"),
            ("style", "bad"),
            ("output_format", "gif"),
            ("response_format", "url"),
        ] {
            let body = json!({"model":"local","prompt":"trees",(key):value});
            for edit in [false, true] {
                let err = parse(
                    "application/json",
                    &serde_json::to_vec(&body).unwrap(),
                    edit,
                )
                .err()
                .unwrap();
                assert!(err.contains(key));
                if value == "url" {
                    assert!(err.contains("b64_json") && err.contains("does not host"));
                }
            }
        }
        assert!(parse(
            "application/json",
            br#"{"model":"local","prompt":"trees","typo":true}"#,
            false
        )
        .is_err());
    }

    #[tokio::test]
    async fn image_error_codes_match_chat() {
        for (status, code) in [
            (400, "invalid_request"),
            (404, "not_found"),
            (503, "unavailable"),
        ] {
            let reply = error(status, "message");
            assert_eq!(reply.status(), status);
            let body = reply.into_body().collect().await.unwrap().to_bytes();
            let value: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(value["error"]["code"], code);
            assert_eq!(value, crate::api::error_json(status, "message"));
        }
    }

    #[tokio::test]
    async fn incomplete_body_releases_admission() {
        let (_tx, mut stop) = tokio::sync::watch::channel(false);
        let slot = Semaphore::new(1);
        let result = async {
            let _permit = slot.try_acquire().unwrap();
            upload(
                std::future::pending::<Result<(), ()>>(),
                std::time::Duration::ZERO,
                &mut stop,
            )
            .await
        }
        .await;
        assert_eq!(result.unwrap_err().0, 408);
        assert_eq!(slot.available_permits(), 1);
    }

    #[tokio::test]
    async fn shutdown_signals_and_drains_blocking_job() {
        let (tx, mut stop) = tokio::sync::watch::channel(false);
        let slot = Arc::new(Semaphore::new(1));
        let permit = slot.clone().try_acquire_owned().unwrap();
        let flag = Arc::new(AtomicBool::new(false));
        let guard = Cancel(flag.clone());
        let work = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let start = std::time::Instant::now();
            while !flag.load(Ordering::Acquire) {
                assert!(start.elapsed().as_secs() < 2);
                std::thread::yield_now();
            }
            error(503, "cancelled")
        });
        tx.send_replace(true);
        assert_eq!(await_job(work, guard, &mut stop).await.status(), 503);
        assert_eq!(slot.available_permits(), 1);
    }

    #[tokio::test]
    async fn shutdown_sends_terminal_image_event() {
        let slot = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        let (_send, rx) = events();
        let (signal, stop) = tokio::sync::watch::channel(false);
        let flag = Arc::new(AtomicBool::new(false));
        let mut body = streaming(rx, false, Cancel(flag.clone()), Arc::new(slot), stop).into_body();
        signal.send_replace(true);
        let frame = body.frame().await.unwrap().unwrap().into_data().unwrap();
        assert!(frame.starts_with(b"event: error"));
        assert!(std::str::from_utf8(&frame).unwrap().contains("stopping"));
        assert!(flag.load(Ordering::Acquire));
        assert!(body.frame().await.is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn silent_stream_keeps_alive_until_completion() {
        let slot = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        let (send, rx) = events();
        let (_stop, stop) = tokio::sync::watch::channel(false);
        let mut body =
            streaming(rx, false, Cancel(Arc::default()), Arc::new(slot), stop).into_body();
        let start = tokio::time::Instant::now();
        for seconds in [15, 30] {
            let frame = body.frame().await.unwrap().unwrap().into_data().unwrap();
            assert_eq!(frame, ": keepalive\n\n");
            assert_eq!(start.elapsed().as_secs(), seconds);
        }
        send(ImageEvent::Completed(json!({})));
        let frame = body.frame().await.unwrap().unwrap().into_data().unwrap();
        assert!(frame.starts_with(b"event: image_generation.completed"));
        assert!(body.frame().await.is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn disconnect_signals_worker_and_drains_before_readmission() {
        let slots = Arc::new(Semaphore::new(1));
        let permit = Arc::new(slots.clone().try_acquire_owned().unwrap());
        let worker = permit.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let guard = Cancel(cancel.clone());
        let (send, rx) = events();
        let (_stop, stop) = tokio::sync::watch::channel(false);
        let mut body = streaming(rx, false, guard, permit, stop).into_body();
        let frame = body.frame().await.unwrap().unwrap().into_data().unwrap();
        assert_eq!(frame, ": keepalive\n\n");
        let work = tokio::task::spawn_blocking(move || {
            let _permit = worker;
            send(ImageEvent::Stage("conditioning"));
            let start = std::time::Instant::now();
            while !cancel.load(Ordering::Acquire) {
                assert!(start.elapsed().as_secs() < 2);
                std::thread::yield_now()
            }
        });
        assert!(body.frame().await.is_some());
        assert!(slots.try_acquire().is_err());
        drop(body);
        work.await.unwrap();
        assert!(slots.try_acquire().is_ok())
    }

    #[tokio::test]
    async fn bounded_events_keep_latest_and_terminal() {
        for edit in [false, true] {
            let (send, mut rx) = events();
            for index in 0..3 {
                send(ImageEvent::Step {
                    current: index + 1,
                    total: 4,
                });
                send(ImageEvent::Preview {
                    index,
                    png: vec![1],
                });
            }
            send(ImageEvent::Completed(json!({"b64_json":"AA=="})));
            drop(send);
            assert!(matches!(
                rx.next().await,
                ImageEvent::Step { current: 3, .. }
            ));
            let prefix = if edit {
                "image_edit"
            } else {
                "image_generation"
            };
            for suffix in ["partial_image", "completed"] {
                let data = event_bytes(rx.next().await, edit);
                let mut lines = std::str::from_utf8(&data).unwrap().lines();
                assert_eq!(lines.next().unwrap(), format!("event: {prefix}.{suffix}"));
                let event: Value =
                    serde_json::from_str(lines.next().unwrap().strip_prefix("data: ").unwrap())
                        .unwrap();
                assert_eq!(event["type"], format!("{prefix}.{suffix}"));
                if suffix == "partial_image" {
                    assert_eq!(event["partial_image_index"], 2)
                }
            }
        }
    }
}

#[test]
fn inference_error_keeps_detail_in_one_sse_frame() {
    let msg = "failed to decode\ninvalid tile";
    let frame = event_bytes(ImageEvent::Failed(msg.into()), true);
    let text = std::str::from_utf8(&frame).unwrap();
    let data = text
        .strip_prefix("event: error\ndata: ")
        .unwrap()
        .strip_suffix("\n\n")
        .unwrap();
    assert!(!data.contains('\n'));
    assert_eq!(
        serde_json::from_str::<Value>(data).unwrap()["error"]["message"],
        msg
    );
}
