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
type Reply = Response<Full<Bytes>>;
fn response(status: u16, v: Value) -> Reply {
    Response::builder()
        .status(status)
        .header("Content-Type", "application/json")
        .body(Full::new(Bytes::from(v.to_string())))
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
                    "id":id, "object":"model", "kind":"image", "created":0, "owned_by":"local",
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
        let work = tokio::task::spawn_blocking(move || {
            let _slot = slot;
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
            if let Err(e) = job.local_only(&self.manifest) {
                return error(400, &e);
            }
            if let Some(raw) = report {
                job.accept_report(&raw)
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
                    response(200, v)
                }
                Err(_) => {
                    eprintln!("image worker: inference failed");
                    error(503, "image inference failed")
                }
            }
        });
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
            loop {
                let (stream, _) = tokio::select! {
                accept=listener.accept()=>accept.map_err(|e|e.to_string())?,
                _=reclaim.tick()=>{
                    if state.cache.state() == State::Resident {
                        let worker=state.clone();
                        tokio::task::spawn_blocking(move || worker.reclaim_idle());
                    }
                    continue;
                }
                _=term.recv()=>{
                    state.stopping.send_replace(true);
                    // A disconnected request still holds the slot in spawn_blocking.
                    let _drained = state.slot.acquire().await;
                    state.cache.pressure();
                    return Ok(())
                }
                };
                let state = state.clone();
                tokio::spawn(async move {
                    let svc = hyper::service::service_fn(move |req| {
                        let s = state.clone();
                        async move { Ok::<_, Infallible>(s.answer(req).await) }
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(hyper_util::rt::TokioIo::new(stream), svc)
                        .await;
                });
            }
        })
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
}
