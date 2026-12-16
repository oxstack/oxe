//! Local-only supervisor API. The inference child never links the control crate.
use super::*;
use oxe_control::{
    admission::Fit,
    capabilities::ControlCapabilities,
    catalog::CATALOG,
    launch::Integration,
    status::{ControlStatus, HardwareSnapshot, ModelState},
};
use oxe_supervisor::State;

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

pub(super) fn route(
    req: Request<Incoming>,
    host: Arc<Host>,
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
    let value = match (req.method(), path) {
        (&Method::GET, "capabilities") => json!(ControlCapabilities::default()),
        (&Method::GET, "status") => json!(host.control_status()),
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
        (&Method::GET, "events") => return events(host),
        _ => return error_body(StatusCode::NOT_FOUND, "unknown control route"),
    };
    json_response(StatusCode::OK, value)
}

fn events(host: Arc<Host>) -> Response<ServeBody> {
    let rx = host.jobs.subscribe();
    let stream =
        futures_util::stream::unfold((host, rx, true), |(host, mut rx, initial)| async move {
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
                    json!({"status":host.control_status(),"jobs":host.jobs.list()}),
                ),
                Some(Event::Status) => ("status", json!(host.control_status())),
                Some(Event::Jobs) => ("jobs", json!(host.jobs.list())),
            };
            let frame = Frame::data(Bytes::from(format!("event: {name}\ndata: {value}\n\n")));
            Some((Ok::<_, Infallible>(frame), (host, rx, false)))
        });
    Response::builder()
        .header("Content-Type", "text/event-stream")
        .header("Cache-Control", "no-store")
        .body(StreamBody::new(stream).boxed())
        .unwrap()
}

impl Host {
    pub(super) fn recommended(&self) -> Option<String> {
        let text = |m: &ModelConfig| !m.image() && m.audio_kind().is_none();
        if let Ok(lifecycle) = self.lifecycle.try_lock() {
            let s = lifecycle.status();
            if s.state == State::Ready {
                if let Some(id) = s
                    .model
                    .filter(|id| self.cfg.models.get(*id).is_some_and(text))
                {
                    return Some(id.into());
                }
            }
        }
        self.cfg
            .models
            .iter()
            .find(|(_, m)| text(m))
            .map(|(id, _)| id.clone())
    }

    fn integrations(&self, address: SocketAddr, keyed: bool) -> Value {
        let model = self.recommended();
        let text: Vec<_> = self
            .cfg
            .models
            .iter()
            .filter(|(_, m)| !m.image() && m.audio_kind().is_none())
            .map(|(id, _)| id.as_str())
            .collect();
        let plan = |tool: Integration| {
            if !keyed {
                if let Some(p) = model
                    .as_deref()
                    .and_then(|id| tool.plan(address, &text, id).ok())
                {
                    return json!(p);
                }
            }
            json!({"binary":tool.binary(),"available":tool.available(),"command":null,"reason":if keyed{"keyless loopback required"}else{"no eligible text model"}})
        };
        json!({"model":model,"claude":plan(Integration::Claude),"codex":plan(Integration::Codex)})
    }

    fn catalog(&self) -> Value {
        let available = server::cache::meminfo().1;
        let (pid, active) = self
            .lifecycle
            .try_lock()
            .ok()
            .map(|l| {
                let s = l.status();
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
        for row in installed["data"].as_array_mut().unwrap() {
            let Some(base) = row["id"].as_str().and_then(|id| self.resolve_base(id)) else {
                continue;
            };
            let Some(model) = self.models.get(base) else {
                continue;
            };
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

    fn control_status(&self) -> ControlStatus {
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
        let lifecycle = self.lifecycle.try_lock().ok();
        let status = lifecycle.as_ref().map(|l| l.status());
        let sleeping = self
            .sleeping
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .filter(|(pid, _, _)| Some(*pid) == status.as_ref().and_then(|s| s.pid));
        let state = match status.as_ref().map(|s| s.state) {
            _ if audio.is_some() || image.is_some() => ModelState::Busy,
            _ if sleeping.is_some() => ModelState::Hibernated,
            Some(State::Ready) if active_requests > 0 => ModelState::Busy,
            Some(State::Ready) => ModelState::Ready,
            Some(State::Stopped) if active_requests == 0 => ModelState::Empty,
            Some(State::Backoff | State::Failed) => ModelState::Offline,
            _ => ModelState::Loading,
        };
        let model = audio
            .or(image)
            .or_else(|| status.as_ref()?.model.map(str::to_owned))
            .filter(|_| state != ModelState::Empty);
        let active_backend = if matches!(state, ModelState::Ready | ModelState::Busy) {
            model
                .as_ref()
                .and_then(|id| self.cfg.models.get(id))
                .map(|m| {
                    {
                        if m.image() {
                            "image"
                        } else if m.audio_kind().is_some() {
                            "audio"
                        } else if m.arguments.windows(2).any(|a| a == ["--engine", "stub"]) {
                            "stub"
                        } else if cfg!(target_os = "macos") {
                            "native"
                        } else {
                            "CPU"
                        }
                    }
                    .to_owned()
                })
        } else {
            None
        };
        ControlStatus {
            hardware: HardwareSnapshot {
                silicon: silicon().into(),
                os: std::env::consts::OS.into(),
                total_bytes,
                available_bytes,
                used_bytes: total_bytes
                    .zip(available_bytes)
                    .map(|(t, a)| t.saturating_sub(a)),
                available_accelerators,
                active_backend,
            },
            model,
            state,
            warm_kv_tokens: sleeping.map(|(_, n, _)| n),
            active_requests,
            queued_requests: self.cfg.max_waiters - self.waiters.available_permits(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn loopback_policy_events_and_cancellation() {
        let host = Arc::new(Host::new(Config::empty(PathBuf::new())).unwrap());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let id = host.jobs.enqueue("qwen4", Some(42)).unwrap();
        let server = host.clone();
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
                        async move { Ok::<_, Infallible>(route(req, host, address, peer, false)) }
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
