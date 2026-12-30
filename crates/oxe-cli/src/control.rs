//! Local-only supervisor API.
use super::*;
#[path = "advertise.rs"]
mod advertise;
use oxe_control::{
    admission::Fit,
    capabilities::ControlCapabilities,
    catalog::{ModelRoute, CATALOG},
    launch::Integration,
    status::{ControlStatus, HardwareSnapshot, ModelState, ParkedWorker},
};
use oxe_supervisor::{lifecycle::Status, State};

fn allowed(headers: &hyper::HeaderMap, address: SocketAddr, peer: SocketAddr) -> bool {
    if !address.ip().is_loopback() || !peer.ip().is_loopback() {
        return false;
    }
    let mut hosts = headers.get_all("host").iter();
    let Some(host) = hosts.next().and_then(|h| h.to_str().ok()) else {
        return false;
    };
    if hosts.next().is_some()
        || !(host == address.to_string() || host == format!("localhost:{}", address.port()))
    {
        return false;
    }
    let mut origins = headers.get_all("origin").iter();
    origins
        .next()
        .is_none_or(|h| h.as_bytes() == format!("http://{host}").as_bytes())
        && origins.next().is_none()
}

pub(super) async fn route(
    req: Request<Incoming>,
    live: Arc<LiveHost>,
    address: SocketAddr,
    peer: SocketAddr,
    keyed: bool,
) -> Response<ServeBody> {
    if !allowed(req.headers(), address, peer) || req.uri().authority().is_some() {
        return error_body(StatusCode::FORBIDDEN, "local control only");
    }
    let Some(path) = req.uri().path().strip_prefix("/_control/v1/") else {
        return error_body(StatusCode::NOT_FOUND, "unknown protocol");
    };
    if path == "advertise" && matches!(*req.method(), Method::GET | Method::PUT) {
        return advertise::handle(req, live).await;
    }
    if req.method() == Method::POST && path == "reload" {
        return reload(live).await;
    }
    if req.method() == Method::POST && path == "unload" {
        return unload(live).await;
    }
    let host = live.current.read().await;
    let value = match (req.method(), path) {
        (&Method::GET, "decisions") => match oxe_control::decision_limit(req.uri().query()) {
            Ok(limit) => live.decisions.snapshot(limit, 0),
            Err(msg) => return error_body(StatusCode::BAD_REQUEST, msg),
        },
        (&Method::GET, "capabilities") => json!(host.control_capabilities()),
        (&Method::GET, "status") => {
            host.refresh_child_throughput().await;
            host.control_status()
        }
        (&Method::GET, "models") => host.catalog(),
        (&Method::GET, "integrations") => host.integrations(address, keyed),
        (&Method::GET, "jobs") => json!({"jobs":host.jobs.list()}),
        (&Method::POST, path) => {
            let id = path
                .strip_prefix("jobs/")
                .and_then(|p| p.strip_suffix("/cancel"))
                .and_then(|p| p.parse().ok());
            if !id.is_some_and(|id| host.jobs.cancel(id)) {
                return error_body(StatusCode::NOT_FOUND, "no cancellable job");
            }
            json!({"id":id,"state":"Cancelled"})
        }
        (&Method::GET, "events") => return events(live.clone(), &host.jobs),
        _ => return error_body(StatusCode::NOT_FOUND, "unknown control route"),
    };
    json_response(StatusCode::OK, value)
}

async fn unload(live: Arc<LiveHost>) -> Response<ServeBody> {
    let Ok(permit) = live.reload.clone().try_acquire_owned() else {
        return error_body(StatusCode::CONFLICT, "reload or unload already in progress");
    };
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let host = live.current.blocking_read();
        let busy = || {
            error_body(
                StatusCode::CONFLICT,
                "engine busy, wait for active requests to finish before unloading",
            )
        };
        let Ok(_admission) = live.request_admission.try_write() else {
            return busy();
        };
        if host.active_requests.load(Ordering::Acquire) > 0
            || host.gate.active() > 0
            || host
                .audio_active
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_some()
            || host
                .image_active
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_some()
        {
            return busy();
        }
        match host.unload_idle() {
            Ok((model, status)) => {
                host.jobs.notify(Event::Status);
                json_response(StatusCode::OK, json!({"unloaded": model, "status": status}))
            }
            Err(e) => error_body(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
        }
    })
    .await
    .unwrap_or_else(|_| error_body(StatusCode::INTERNAL_SERVER_ERROR, "unload failed"))
}

async fn reload(live: Arc<LiveHost>) -> Response<ServeBody> {
    if live.current.read().await.direct {
        return error_body(
            StatusCode::BAD_REQUEST,
            "Direct listeners cannot reload a model catalog. Restart oxe serve with the model file, or start oxe serve --config PATH to enable catalog reload.",
        );
    }
    let Ok(permit) = live.reload.clone().try_acquire_owned() else {
        return error_body(StatusCode::CONFLICT, "reload or unload already in progress");
    };
    // Prepare the entire replacement off the HTTP executor. A failed parse or
    // model check leaves both the current catalog and its child untouched.
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let (path, fair_ms) = {
            let current = live.current.blocking_read();
            (current.cfg.path.clone(), current.fair_ms)
        };
        let next = match Config::load(&path).and_then(|cfg| Host::with_quantum(cfg, fair_ms)) {
            Ok(host) => host,
            Err(e) => return error_body(StatusCode::BAD_REQUEST, &e),
        };
        reload_host(&live, next, false)
    })
    .await
    .unwrap_or_else(|_| error_body(StatusCode::INTERNAL_SERVER_ERROR, "reload failed"))
}

fn reload_host(live: &LiveHost, mut next: Host, saved: bool) -> Response<ServeBody> {
    let applied = |reloaded: bool, restarted_active: bool, models: Vec<String>| {
        json_response(
            StatusCode::OK,
            json!(oxe_control::advertise::AdvertiseApplyResponse {
                saved: true,
                reloaded,
                restarted_active,
                needs_reload: !reloaded,
                models,
                reason: (!reloaded).then(|| "engine busy".into()),
            }),
        )
    };
    let mut current = live.current.blocking_write();
    if saved {
        live.pending_reload.store(true, Ordering::Release);
    }
    // Requests pin their generation through admission and streaming. Never
    // launch a second supervisor alongside an active or queued turn.
    next.jobs = current.jobs.clone();
    if let Some(worker) = current.mesh_worker.get() {
        if !worker.matches_catalog(&next.cfg) {
            return error_body(
                StatusCode::CONFLICT,
                "restart required to replace the mesh GGUF model",
            );
        }
        let _ = next.mesh_worker.set(worker.clone());
    }
    let previous = std::mem::replace(&mut *current, Arc::new(next));
    let mut old = match Arc::try_unwrap(previous) {
        Ok(host) => host,
        Err(busy) => {
            *current = busy;
            if saved {
                return applied(false, false, Vec::new());
            }
            return error_body(StatusCode::CONFLICT, "engine busy, retry reload when idle");
        }
    };
    if let Err(e) = old.evict_image() {
        *current = Arc::new(old);
        return error_body(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string());
    }
    let resident = old
        .lifecycle
        .get_mut()
        .unwrap_or_else(|e| e.into_inner())
        .status()
        .model
        .map(str::to_owned);
    let mut restarted = resident.is_some();
    if let Some(id) = resident.filter(|id| old.can_retain(&current, id)) {
        restarted = false;
        let next = Arc::get_mut(&mut current).expect("unpublished catalog");
        next.models
            .insert(id.clone(), old.models.remove(&id).unwrap());
        next.endpoints
            .insert(id.clone(), old.endpoints.remove(&id).unwrap());
        next.auths
            .insert(id.clone(), old.auths.remove(&id).unwrap());
        std::mem::swap(&mut old.cfg, &mut next.cfg);
        std::mem::swap(&mut old.models, &mut next.models);
        std::mem::swap(&mut old.routes, &mut next.routes);
        std::mem::swap(&mut old.public, &mut next.public);
        std::mem::swap(&mut old.editable_images, &mut next.editable_images);
        std::mem::swap(&mut old.declarative_images, &mut next.declarative_images);
        std::mem::swap(&mut old.image_capabilities, &mut next.image_capabilities);
        std::mem::swap(&mut old.endpoints, &mut next.endpoints);
        std::mem::swap(&mut old.auths, &mut next.auths);
        std::mem::swap(&mut old, next);
        // The old ticker held a Weak to the retired Arc.
        current.ticker.store(false, Ordering::Release);
        current.start_ticker();
    } else if let Err(e) = old.shutdown() {
        *current = Arc::new(old);
        return error_body(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string());
    }
    live.pending_reload.store(false, Ordering::Release);
    let catalog = current.catalog();
    current.jobs.notify(Event::Catalog);
    current.jobs.notify(Event::Status);
    if saved {
        applied(
            true,
            restarted,
            current.public.iter().map(|r| r.alias.clone()).collect(),
        )
    } else {
        json_response(StatusCode::OK, catalog)
    }
}

impl LiveHost {
    async fn event_status(&self) -> Value {
        let snapshot = {
            let host = self.current.read().await;
            // Frequent throughput events reuse the resident hardware sample.
            (host.active_requests.load(Ordering::Acquire) == 0).then(Host::empty_status)
        };
        let mut delay = Duration::from_millis(2);
        loop {
            // Neither the catalog guard nor a strong host reference may survive
            // a retry: reload needs the writer lock and exclusive Arc ownership.
            {
                let host = self.current.read().await;
                if let Some(lifecycle) = host.try_lifecycle() {
                    return host.refresh_status(&lifecycle, snapshot);
                }
                // An unchanged Ready probe publishes no event.
                let cache = host.last_status.lock().unwrap_or_else(|e| e.into_inner());
                if cache.state == ModelState::Ready
                    && host.active_requests.load(Ordering::Acquire) == 0
                {
                    return host.status_value(&cache);
                }
            }
            tokio::time::sleep(delay).await;
            delay = (delay * 2).min(Duration::from_millis(100));
        }
    }
}

fn events(live: Arc<LiveHost>, jobs: &Arc<Jobs>) -> Response<ServeBody> {
    let rx = jobs.subscribe();
    let jobs = jobs.clone();
    let stream = futures_util::stream::unfold(
        (live, jobs, rx, true),
        |(live, jobs, mut rx, initial)| async move {
            let event = if initial {
                None
            } else {
                match rx.recv().await {
                    Ok(e) => Some(e),
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => None,
                    Err(_) => return None,
                }
            };
            let (name, value) = match event {
                None => (
                    "snapshot",
                    json!({"status":live.event_status().await,"jobs":jobs.list(),"catalog_revision":jobs.catalog_revision()}),
                ),
                Some(Event::Catalog) => (
                    "catalog",
                    json!({"catalog_revision":jobs.catalog_revision()}),
                ),
                Some(Event::Status) => ("status", live.event_status().await),
                Some(Event::Jobs) => ("jobs", json!(jobs.list())),
            };
            let frame = Frame::data(Bytes::from(format!("event: {name}\ndata: {value}\n\n")));
            Some((Ok::<_, Infallible>(frame), (live, jobs, rx, false)))
        },
    );
    Response::builder()
        .header("Content-Type", "text/event-stream")
        .header("Cache-Control", "no-store")
        .body(StreamBody::new(stream).boxed())
        .unwrap()
}

impl ModelConfig {
    pub(super) fn route_metadata<'a>(&self, base_id: &'a str, mode: &'a str) -> ModelRoute<'a> {
        let kind = if self.image() {
            "image"
        } else if self.audio_kind().is_some() {
            "audio"
        } else {
            "text"
        };
        ModelRoute {
            base_id,
            mode,
            kind,
        }
    }
}

impl Host {
    fn control_capabilities(&self) -> ControlCapabilities {
        ControlCapabilities {
            direct: self.direct,
            can_reload: !self.direct,
            can_edit_catalog: !self.direct,
            config_path: (!self.direct).then(|| {
                std::path::absolute(&self.cfg.path).unwrap_or_else(|_| self.cfg.path.clone())
            }),
            ..Default::default()
        }
    }

    fn selectable_text_routes(&self) -> impl Iterator<Item = &profiles::Route> {
        self.public.iter().filter(|route| {
            self.cfg.models[&route.child]
                .route_metadata(&route.base, route.mode)
                .selectable_text()
        })
    }

    pub(super) fn recommended(&self) -> Option<String> {
        if let Some(lifecycle) = self.try_lifecycle() {
            self.observe_lifecycle(&lifecycle);
        }
        let cache = self.last_status.lock().unwrap_or_else(|e| e.into_inner());
        let preferred = matches!(cache.state, ModelState::Ready | ModelState::Busy)
            .then_some(cache.model.as_deref())
            .flatten();
        self.selectable_text_routes()
            .find(|r| Some(r.alias.as_str()) == self.cfg.recommended_model.as_deref())
            .or_else(|| {
                self.selectable_text_routes()
                    .find(|r| Some(r.child.as_str()) == preferred && r.mode == "strict")
            })
            .or_else(|| {
                self.selectable_text_routes()
                    .find(|r| Some(r.alias.as_str()) == preferred)
            })
            .or_else(|| self.selectable_text_routes().find(|r| r.mode == "strict"))
            .or_else(|| self.selectable_text_routes().next())
            .map(|r| r.alias.clone())
    }

    fn integrations(&self, address: SocketAddr, keyed: bool) -> Value {
        let model = self.recommended();
        let text: Vec<_> = self
            .selectable_text_routes()
            .map(|r| r.alias.as_str())
            .collect();
        let plan = |tool: Integration| {
            if !keyed {
                if let Some(p) = model
                    .as_deref()
                    .and_then(|id| tool.plan(address, &text, id).ok())
                {
                    let mut plan = json!(p);
                    plan["supported"] = true.into();
                    return plan;
                }
            }
            json!({"supported":false,"binary":tool.binary(),"available":tool.available(),"command":null,"reason":if keyed{"keyless loopback required"}else{"no eligible text model"}})
        };
        json!({"model":model,"claude":plan(Integration::Claude),"codex":plan(Integration::Codex)})
    }

    fn catalog(&self) -> Value {
        let available = server::cache::meminfo().1;
        let (pid, active) = self
            .try_lifecycle()
            .map(|l| {
                let s = self.observe_lifecycle(&l);
                (s.pid, s.model.map(str::to_owned))
            })
            .unwrap_or_default();
        // MemAvailable already credits reclaimable file pages on Linux.
        #[cfg(target_os = "linux")]
        let resident = pid
            .and_then(|pid| {
                let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
                status
                    .lines()
                    .find_map(|l| l.strip_prefix("RssAnon:"))?
                    .split_whitespace()
                    .next()?
                    .parse::<u64>()
                    .ok()?
                    .checked_mul(1024)
            })
            .unwrap_or(0);
        #[cfg(not(target_os = "linux"))]
        let resident = pid
            .and_then(oxe_supervisor::memory::process_rss_bytes)
            .unwrap_or(0);
        let mut installed = self.models_body();
        // Strict, fast and turbo aliases share one filesystem observation.
        let mut sidecars = BTreeMap::new();
        for row in installed["data"].as_array_mut().unwrap() {
            if row.get("oxe_hints").is_some() {
                // /v1/models distinguishes realtime from transcription.
                row["kind"] = json!("audio");
            }
            let Some(base) = row["id"].as_str().and_then(|id| self.resolve_base(id)) else {
                continue;
            };
            let Some(model) = self.models.get(base) else {
                continue;
            };
            let sidecar = sidecars.entry(base).or_insert_with(|| {
                self.cfg
                    .models
                    .get(base)
                    .filter(|m| !m.image())
                    .and_then(|m| {
                        oxe_control::catalog::stq_sidecar(&m.model, self.endpoints.get(base)?.nemo)
                    })
            });
            if let Some((extension, bytes)) = sidecar {
                row["stq_sidecar_extension"] = json!(extension);
                row["stq_sidecar_bytes"] = json!(bytes);
            }
            let required = model.required_available_bytes;
            let loaded = pid.is_some() && active.as_deref() == Some(base);
            row["required_available_bytes"] = json!(required);
            row["fit"] = json!(available.map(|free| {
                if loaded || free >= required {
                    Fit::FitsComfortably
                } else if free.saturating_add(resident) >= required {
                    Fit::SwapActiveModel
                } else {
                    Fit::ExceedsMemory
                }
            }));
        }
        for (id, m) in &self.cfg.models {
            if !m.advertised {
                installed["data"].as_array_mut().unwrap().push(json!({"id":id,"base_id":id,"kind":m.route_metadata(id,"strict").kind,"advertised":false}));
            }
        }
        let curated: Vec<_> = CATALOG
            .iter()
            .map(|c| {
                let mut value = json!(c);
                value["fit"] =
                    json!(available.map(|free| c.estimate.fit(free >> 20, resident >> 20, None)));
                value
            })
            .collect();
        json!({"installed":installed["data"],"curated":curated})
    }

    fn try_lifecycle(&self) -> Option<std::sync::MutexGuard<'_, Lifecycle>> {
        match self.lifecycle.try_lock() {
            Ok(guard) => Some(guard),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }

    pub(super) fn observe_lifecycle<'a>(&self, lifecycle: &'a Lifecycle) -> Status<'a> {
        let status = lifecycle.status();
        // Keep the last hardware sample. Never probe the host on the chat path.
        let mut cache = self.last_status.lock().unwrap_or_else(|e| e.into_inner());
        self.update_status(&mut cache, &status);
        status
    }

    pub(super) fn empty_status() -> ControlStatus {
        let (total_bytes, available_bytes) = server::cache::meminfo();
        let mut available_accelerators = vec![];
        for (node, name) in [
            ("/dev/fastrpc-cdsp", "Hexagon CDSP"),
            ("/dev/dri/renderD128", "GPU render node"),
        ] {
            if Path::new(node).exists() {
                available_accelerators.push(name.to_owned());
            }
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            available_accelerators.push("Metal".into());
            if oxe_ane::macos::available() {
                available_accelerators.push("Apple Neural Engine".into());
            }
        }
        ControlStatus {
            parked_workers: Vec::new(),
            has_unloadable_workers: false,
            mesh_peers: Vec::new(),
            latin_vocab_only: None,
            hardware: HardwareSnapshot {
                desktop_reclaim: None,
                silicon: silicon().into(),
                os: std::env::consts::OS.into(),
                total_bytes,
                available_bytes,
                used_bytes: total_bytes
                    .zip(available_bytes)
                    .map(|(t, a)| t.saturating_sub(a)),
                available_accelerators,
                adreno_vulkan: profiles::adreno_vulkan(),
                engine: Default::default(),
            },
            model: None,
            state: ModelState::Empty,
            warm_kv_tokens: None,
            active_requests: 0,
            queued_requests: 0,
        }
    }

    pub(super) fn refresh_status(
        &self,
        lifecycle: &Lifecycle,
        snapshot: Option<ControlStatus>,
    ) -> Value {
        let mut cache = self.last_status.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(snapshot) = snapshot {
            *cache = snapshot;
        }
        self.update_status(&mut cache, &lifecycle.status());
        self.status_value(&cache)
    }

    fn status_value(&self, cache: &ControlStatus) -> Value {
        let mut status = json!(cache);
        let mut parked = Vec::new();
        // The pressure ticker can hold the image lock while waiting on the lifecycle.
        if let Ok(idle) = self.idle_image.try_lock() {
            if let Some(model) = idle.as_ref().and_then(|img| {
                let status = img.child.status();
                status.model.filter(|_| status.pid.is_some())
            }) {
                parked.push(ParkedWorker {
                    model: model.into(),
                    kind: "image".into(),
                });
            }
        }
        let audio_active = self.audio_active.lock().unwrap_or_else(|e| e.into_inner());
        parked.extend(
            self.audio_companions
                .iter()
                .filter(|(id, companion)| {
                    audio_active.as_ref() != Some(*id) && companion.resident()
                })
                .map(|(id, _)| ParkedWorker {
                    model: id.clone(),
                    kind: "audio".into(),
                }),
        );
        drop(audio_active);
        status["has_unloadable_workers"] = json!(
            self.active_requests.load(Ordering::Acquire) == 0
                && (!parked.is_empty()
                    || matches!(cache.state, ModelState::Ready | ModelState::Hibernated))
        );
        status["parked_workers"] = json!(parked);
        if let Some(model) = &cache.model {
            // Instant routes share the resident child. Report that child's default mode.
            let mut routes = self.public.iter().filter(|r| r.child == *model);
            if let Some(route) = routes
                .clone()
                .find(|r| r.alias == *model)
                .or_else(|| routes.next())
            {
                status["model_mode"] = json!(route.mode);
            }
        }
        // Sample transient handoffs even when serving a cached lifecycle snapshot.
        let peers = self.attach_mesh(&mut status["hardware"]);
        status["mesh_peers"] = peers;
        status
    }

    fn control_status(&self) -> Value {
        let snapshot = Some(Self::empty_status());
        match self.try_lifecycle() {
            Some(lifecycle) => self.refresh_status(&lifecycle, snapshot),
            None => self.status_value(&self.last_status.lock().unwrap_or_else(|e| e.into_inner())),
        }
    }

    fn update_status(&self, snapshot: &mut ControlStatus, status: &Status<'_>) {
        let active_requests = self.active_requests.load(Ordering::Acquire);
        let audio = self
            .audio_active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let image = self
            .image_active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let sleeping = self
            .sleeping
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .filter(|(pid, _, _)| Some(*pid) == status.pid);
        let state = match status.state {
            _ if audio.is_some() || image.is_some() => ModelState::Busy,
            _ if sleeping.is_some() => ModelState::Hibernated,
            State::Ready if active_requests > 0 => ModelState::Busy,
            State::Ready => ModelState::Ready,
            State::Stopped if active_requests == 0 => ModelState::Empty,
            State::Backoff | State::Failed => ModelState::Offline,
            _ => ModelState::Loading,
        };
        let model = audio
            .or(image)
            .or_else(|| status.model.map(str::to_owned))
            .filter(|_| state != ModelState::Empty);
        // Only the current child can attest its backend. Accelerator discovery
        // and launch flags say nothing about runtime fallback.
        snapshot.hardware.desktop_reclaim = status.desktop_reclaim;
        snapshot.hardware.engine = if matches!(state, ModelState::Ready | ModelState::Busy)
            && model.as_deref() == status.model
        {
            self.child_telemetry
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .filter(|(pid, _)| Some(*pid) == status.pid)
                .map(|(_, backend)| backend.clone())
                .unwrap_or_default()
        } else {
            Default::default()
        };
        let enabled = |key: &str| self.cfg.environment.get(key).is_some_and(|v| v == "1");
        snapshot.latin_vocab_only = Some(oxe_control::status::LatinVocabOnly {
            qwen4: enabled("OXE_QWEN4_LATIN_VOCAB_ONLY"),
            nemo: enabled("OXE_NEMO_LATIN_VOCAB_ONLY"),
        });
        snapshot.model = model;
        snapshot.state = state;
        snapshot.warm_kv_tokens = sleeping.map(|(_, n, _)| n);
        snapshot.active_requests = active_requests;
        snapshot.queued_requests = self.cfg.max_waiters - self.waiters.available_permits();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn unload_conflicts_with_other_control_or_admission() {
        let cfg = Config::empty("models.toml".into());
        let host = Arc::new(Host::new(cfg).unwrap());
        let live = LiveHost::new(host.clone());
        {
            let _permit = live.reload.try_acquire().unwrap();
            assert_eq!(unload(live.clone()).await.status(), StatusCode::CONFLICT);
        }
        {
            let _request = live.request_admission.read().await;
            assert_eq!(unload(live.clone()).await.status(), StatusCode::CONFLICT);
        }
        {
            let _lease = host.gate.acquire_operation().await.unwrap();
            assert_eq!(unload(live.clone()).await.status(), StatusCode::CONFLICT);
        }
        {
            let activity = Activity::new(&host, 1);
            assert_eq!(unload(live.clone()).await.status(), StatusCode::CONFLICT);
            assert_eq!(host.active_requests.load(Ordering::Acquire), 1);
            drop(activity);
        }
        assert_eq!(unload(live).await.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn direct_listener_cannot_reload_unrelated_disk_catalog() {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), "[models]\n").unwrap();
        let mut host = Host::new(Config::load(file.path()).unwrap()).unwrap();
        let caps = host.control_capabilities();
        assert!(caps.can_reload && caps.can_edit_catalog && !caps.direct);
        assert_eq!(caps.config_path.as_deref(), Some(file.path()));
        host.direct = true;
        let caps = host.control_capabilities();
        assert!(caps.direct && !caps.can_reload && !caps.can_edit_catalog);
        assert!(caps.config_path.is_none());
        let host = Arc::new(host);
        let live = LiveHost::new(host.clone());
        let response = reload(live.clone()).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert!(String::from_utf8_lossy(&bytes).contains("Restart oxe serve"));
        assert!(Arc::ptr_eq(&host, &*live.current.read().await));
    }

    #[tokio::test]
    async fn reload_succeeds_while_subscriber_waits_for_status() {
        use futures_util::FutureExt;
        let config = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(config.path(), "[models]\n").unwrap();
        let host = Arc::new(Host::new(Config::load(config.path()).unwrap()).unwrap());
        let live = LiveHost::new(host.clone());
        let mut body = events(live.clone(), &host.jobs).into_body();
        {
            let _busy = host.lifecycle.lock().unwrap();
            assert!(body.frame().now_or_never().is_none());
        }
        drop(host);
        // Leave the stream parked in its retry until reload completes.
        let response = tokio::time::timeout(Duration::from_secs(2), reload(live))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert!(body.frame().await.unwrap().is_ok());
        let frame = body.frame().await.unwrap().unwrap().into_data().unwrap();
        assert!(frame.starts_with(b"event: catalog\n"));
    }

    #[tokio::test]
    async fn lagged_snapshot_includes_missed_catalog_revision() {
        let config = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(config.path(), "[models]\n").unwrap();
        let host = Arc::new(Host::new(Config::load(config.path()).unwrap()).unwrap());
        let jobs = host.jobs.clone();
        jobs.notify(Event::Catalog);
        let mut body = events(LiveHost::new(host), &jobs).into_body();
        for expected in [1, 2] {
            if expected == 2 {
                jobs.notify(Event::Catalog);
                for _ in 0..64 {
                    jobs.notify(Event::Jobs);
                }
            }
            let frame = body.frame().await.unwrap().unwrap().into_data().unwrap();
            let payload = std::str::from_utf8(&frame)
                .unwrap()
                .strip_prefix("event: snapshot\ndata: ")
                .unwrap();
            let snapshot: Value = serde_json::from_str(payload).unwrap();
            assert_eq!(snapshot["catalog_revision"], expected);
        }
    }

    #[tokio::test]
    async fn snapshot_recovers_after_unchanged_ready_probe() {
        use futures_util::FutureExt;

        let mut cfg = Config::parse(
            Path::new("models.toml"),
            r#"
binary = "/bin/sleep"
[models.demo]
model = "/bin/sleep"
arguments = ["--engine", "stub"]
context_window = 4096
max_output = 64
[models.demo.allocation_budget]
kv_bytes_per_position = 1
scratch_bytes = 0
mtp_state_bytes = 0
margin_bytes = 1
"#,
        )
        .unwrap();
        cfg.models.insert("aaa".into(), cfg.models["demo"].clone());
        let mut host = Host::new(cfg).unwrap();
        let lifecycle = Lifecycle::new(host.cfg.max_waiters, Policy { idle_timeout: None });
        host.gate = lifecycle.requests();
        host.lifecycle = Mutex::new(lifecycle);
        let host = Arc::new(host);
        let mut model = host.models["demo"].clone();
        model.config.arguments = vec!["2".into()];
        assert_eq!(host.recommended().as_deref(), Some("aaa"));
        let mut body = {
            let mut lifecycle = host.lifecycle.lock().unwrap();
            lifecycle.load(model, Instant::now(), Ok(sample())).unwrap();
            lifecycle
                .poll(Instant::now(), Ok(sample()), || Ok(true))
                .unwrap();
            assert_eq!(lifecycle.status().state, State::Ready);
            assert_eq!(host.control_status()["state"], "Empty");
            let mut body = events(LiveHost::new(host.clone()), &host.jobs).into_body();
            assert!(body.frame().now_or_never().is_none());
            body
        };
        // No Event::Status follows the unlock.
        let frame = tokio::time::timeout(Duration::from_secs(1), body.frame())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .into_data()
            .unwrap();
        let payload = std::str::from_utf8(&frame)
            .unwrap()
            .strip_prefix("event: snapshot\ndata: ")
            .unwrap();
        let snapshot: Value = serde_json::from_str(payload).unwrap();
        assert_eq!(snapshot["status"]["state"], "Ready");
        assert_eq!(snapshot["status"]["model"], "demo");
        assert!(snapshot["status"]["hardware"]["active_backend"].is_null());
        let _guard = host.lifecycle.lock().unwrap();
        assert_eq!(host.control_status(), snapshot["status"]);
        assert!(snapshot["status"]["mesh_peers"].is_array());
        assert_eq!(host.recommended().as_deref(), Some("demo"));
        assert_eq!(
            LiveHost::new(host.clone())
                .event_status()
                .now_or_never()
                .unwrap(),
            snapshot["status"]
        );
    }

    #[tokio::test]
    async fn live_throughput_probes_only_for_watchers_and_explicit_status() {
        let mut host = Host::new(
            Config::parse(
                Path::new("models.toml"),
                r#"
binary = "/bin/sleep"
[models.demo]
model = "/bin/sleep"
arguments = ["--engine", "stub"]
context_window = 4096
max_output = 64
[models.demo.allocation_budget]
kv_bytes_per_position = 1
scratch_bytes = 0
mtp_state_bytes = 0
margin_bytes = 1
"#,
            )
            .unwrap(),
        )
        .unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        host.endpoints.get_mut("demo").unwrap().port = listener.local_addr().unwrap().port();
        let mut lifecycle = Lifecycle::new(host.cfg.max_waiters, Policy { idle_timeout: None });
        lifecycle.prepare_launch_memory(Some(|_, fresh| {
            (
                fresh,
                Some(oxe_control::status::DesktopReclaim {
                    freed_mib: 3000,
                    before_mib: 23000,
                    after_mib: 26000,
                    elapsed_ms: 790,
                    oxe_swap_bytes: 0,
                }),
            )
        }));
        let mut model = host.models["demo"].clone();
        model.config.arguments = vec!["10".into()];
        lifecycle.load(model, Instant::now(), Ok(sample())).unwrap();
        lifecycle
            .poll(Instant::now(), Ok(sample()), || Ok(true))
            .unwrap();
        let pid = lifecycle.status().pid.unwrap();
        host.gate = lifecycle.requests();
        host.lifecycle = Mutex::new(lifecycle);
        *host.child_telemetry.get_mut().unwrap() = Some((
            pid,
            oxe_control::status::EngineTelemetry {
                active_backend: Some("CPU".into()),
                process_swap_bytes: Some(0),
                ..Default::default()
            },
        ));
        let host = Arc::new(host);

        let (polls, generated) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(1)));
        let server = tokio::spawn({
            let (polls, generated) = (polls.clone(), generated.clone());
            async move {
                while let Ok((socket, _)) = listener.accept().await {
                    polls.fetch_add(1, Ordering::Relaxed);
                    let n = generated.load(Ordering::Relaxed);
                    let throughput = if n == 0 {
                        json!({"phase":"idle","active_requests":0,"prompt_tokens":0,
                            "prompt_total":0,"cached_tokens":0,"generated_tokens":0,
                            "last":{"prompt_tokens":10,"cached_tokens":4,"generated_tokens":5,
                                "prefill_tok_s":400.0,"decode_tok_s":42.3}})
                    } else {
                        json!({"phase":"decode","active_requests":1,"prompt_tokens":10,
                            "prompt_total":10,"cached_tokens":4,"generated_tokens":n,
                            "runtime":{"batch":{"active":1,"peak":3},"ttft":{"last_ms":89,"ema_ms":97}},
                            "prefill_tok_s":400.0,"decode_tok_s":42.3})
                    };
                    let service = service_fn(move |request: Request<Incoming>| {
                        assert_eq!(request.uri().path(), "/health");
                        let response = json_response(
                            StatusCode::OK,
                            json!({"status":"ok","throughput":throughput}),
                        );
                        async { Ok::<_, Infallible>(response) }
                    });
                    hyper::server::conn::http1::Builder::new()
                        .serve_connection(TokioIo::new(socket), service)
                        .await
                        .unwrap();
                }
            }
        });

        let _lease = host.gate.try_acquire().unwrap();
        let activity = Activity::new(&host, 1);
        host.start_ticker();
        tokio::time::sleep(THROUGHPUT_TICK_INTERVAL + Duration::from_millis(25)).await;
        assert_eq!(polls.load(Ordering::Relaxed), 0);
        assert!(host.refresh_child_throughput().await);
        let snapshot = host.control_status();
        assert_eq!(snapshot["state"], "Busy");
        assert_eq!(snapshot["hardware"]["active_backend"], "CPU");
        assert_eq!(snapshot["hardware"]["process_swap_bytes"], 0);
        assert_eq!(snapshot["hardware"]["throughput"]["generated_tokens"], 1);
        let hw = &snapshot["hardware"];
        assert_eq!(hw["desktop_reclaim"]["freed_mib"], 3000);
        assert_eq!(hw["throughput"]["runtime"]["ttft"]["last_ms"], 89);
        let health = host.health_body();
        assert_eq!(health["desktop_reclaim"], hw["desktop_reclaim"]);
        assert_eq!(health["throughput"]["runtime"]["batch"]["peak"], 3);
        assert_eq!(host.discovery()["throughput"]["decode_tok_s"], 42.3);

        let mut events = host.jobs.subscribe();
        generated.store(5, Ordering::Relaxed);
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), events.recv())
                .await
                .unwrap()
                .unwrap(),
            Event::Status
        );
        assert_eq!(
            host.control_status()["hardware"]["throughput"]["generated_tokens"],
            5
        );
        assert!(!host.refresh_child_throughput().await);
        assert!(events.try_recv().is_err());
        generated.store(0, Ordering::Relaxed);
        drop(activity);
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), events.recv())
                .await
                .unwrap()
                .unwrap(),
            Event::Status
        );
        let snapshot = host.control_status();
        assert_eq!(snapshot["state"], "Ready");
        assert_eq!(snapshot["hardware"]["desktop_reclaim"]["elapsed_ms"], 790);
        assert_eq!(
            snapshot["hardware"]["throughput"]["last"]["decode_tok_s"],
            42.3
        );
        server.abort();
    }

    #[tokio::test]
    async fn loopback_policy_events_and_cancellation() {
        let host = Arc::new(Host::new(Config::empty(PathBuf::new())).unwrap());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let id = host.jobs.enqueue("qwen4", Some(42)).unwrap();
        let server = LiveHost::new(host.clone());
        let task = tokio::spawn(async move {
            for i in 0..5 {
                let (stream, peer) = listener.accept().await.unwrap();
                let mut address = addr;
                if i == 0 {
                    address.set_ip(Ipv4Addr::UNSPECIFIED.into());
                }
                let host = server.clone();
                tokio::spawn(async move {
                    let service = service_fn(move |req| {
                        let host = host.clone();
                        async move { Ok::<_, Infallible>(route(req, host, address, peer, false).await) }
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(TokioIo::new(stream), service)
                        .await;
                });
            }
        });
        let request = |method: &'static str, path: &'static str, origin: &'static str| async move {
            let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            stream.write_all(format!("{method} /_control/v1/{path} HTTP/1.1\r\nHost: {addr}\r\n{origin}Connection: close\r\n\r\n").as_bytes()).await.unwrap();
            stream
        };
        async fn read_until(stream: &mut tokio::net::TcpStream, needle: &str) {
            tokio::time::timeout(Duration::from_secs(5), async {
                let mut buf = [0; 4096];
                let mut all = String::new();
                while !all.contains(needle) {
                    let n = stream.read(&mut buf).await.unwrap();
                    assert!(n > 0, "{all}");
                    all.push_str(&String::from_utf8_lossy(&buf[..n]));
                }
            })
            .await
            .unwrap();
        }
        read_until(&mut request("GET", "status", "").await, "403").await;
        read_until(
            &mut request(
                "POST",
                "jobs/1/cancel",
                "Origin: https://foreign.example\r\n",
            )
            .await,
            "403",
        )
        .await;
        read_until(&mut request("GET", "jobs", "").await, "Queued").await;
        let mut events = request("GET", "events", "").await;
        read_until(&mut events, "event: snapshot").await;
        read_until(&mut request("POST", "jobs/1/cancel", "").await, "Cancelled").await;
        read_until(&mut events, "Cancelled").await;
        assert!(!host.jobs.cancel(id));
        task.await.unwrap();
    }
    #[test]
    fn exact_authority_and_peer() {
        let addr = "127.0.0.1:4100".parse().unwrap();
        let mut h = hyper::HeaderMap::new();
        assert!(!allowed(&h, addr, addr));
        for bad in ["localhost:4101", "127.0.0.1:04100", "foreign.example:4100"] {
            h.insert("host", bad.parse().unwrap());
            assert!(!allowed(&h, addr, addr));
        }
        h.insert("host", "localhost:4100".parse().unwrap());
        h.insert("origin", "http://localhost:4100".parse().unwrap());
        assert!(allowed(&h, addr, addr));
        assert!(!allowed(&h, addr, "10.0.0.1:4100".parse().unwrap()));
        h.append("origin", "null".parse().unwrap());
        assert!(!allowed(&h, addr, addr));
    }
}
