//! hyper (HTTP/1.1) front end: access checks, body collection, routing into [`crate::service`],
//! SSE streaming.
//!
//! Access (REVIEW-v0.1.1 B1): the backend port is for local clients only. No CORS headers are
//! sent; a request whose `Host` is not a loopback name with the bound port, or whose `Origin` is
//! not loopback (`Sec-Fetch-Site: cross-site` too), gets 403 before its body is read. With an API
//! key (`--api-key-file` / `OXE_API_KEY_FILE`) every route, `/health` included (the controller
//! sends the key on its health polls too), needs `Authorization: Bearer <key>` (or `X-Api-Key`),
//! compared in constant time; else 401.

use crate::engine::Engine;
use crate::service::{handle_for_tenant, Reply, State, Tenant};
use bytes::Bytes;
use hyper::body::{Body, Frame, Incoming};
use hyper::header::HeaderMap;
use hyper::service::service_fn;
use hyper::{Request, Response};
use hyper_util::rt::TokioIo;
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

/// Response body: either one buffer or a channel of SSE frames.
pub enum RBody {
    Full(Option<Bytes>),
    Chan(mpsc::Receiver<String>),
}

impl Body for RBody {
    type Data = Bytes;
    type Error = Infallible;
    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        match self.get_mut() {
            RBody::Full(b) => Poll::Ready(b.take().map(|b| Ok(Frame::data(b)))),
            RBody::Chan(rx) => rx
                .poll_recv(cx)
                .map(|o| o.map(|s| Ok(Frame::data(Bytes::from(s))))),
        }
    }
}

const MAX_BODY: usize = 64 << 20;
/// Most a body buffer is reserved up front from `Content-Length` (a client may claim more than it
/// sends); past it the buffer grows as data arrives, up to [`MAX_BODY`].
pub const PREALLOC_MAX: usize = 4 << 20;

/// Initial buffer size for a body whose `Content-Length` header value is `cl`.
pub fn body_capacity(cl: Option<&str>) -> usize {
    cl.and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(0, |n| n.min(PREALLOC_MAX).min(MAX_BODY))
}

async fn collect(mut b: Incoming, capacity: usize) -> Result<Vec<u8>, String> {
    use std::future::poll_fn;
    let mut out = Vec::with_capacity(capacity);
    loop {
        let f = poll_fn(|cx| Pin::new(&mut b).poll_frame(cx)).await;
        match f {
            None => return Ok(out),
            Some(Err(e)) => return Err(e.to_string()),
            Some(Ok(fr)) => {
                if let Ok(d) = fr.into_data() {
                    out.extend_from_slice(&d);
                    if out.len() > MAX_BODY {
                        return Err("request body too large".into());
                    }
                }
            }
        }
    }
}

fn json_resp(status: u16, v: &serde_json::Value) -> Response<RBody> {
    let mut r = Response::builder()
        .status(status)
        .header("Content-Type", "application/json; charset=utf-8");
    if status == 401 {
        r = r.header("WWW-Authenticate", "Bearer");
    }
    r.body(RBody::Full(Some(Bytes::from(
        serde_json::to_vec(v).unwrap(),
    ))))
    .unwrap()
}

/// Who may talk to this port (B1). Built once at startup; `port` is the bound port.
#[derive(Clone, Debug, Default)]
pub struct Access {
    pub port: u16,
    /// extra accepted Host names (lower case, without port): `--allow-host`, or the specific
    /// non-loopback address given with `--host`
    pub extra_hosts: Vec<String>,
    /// accepted API keys (empty = no key needed)
    pub keys: Vec<Vec<u8>>,
}

use oxe_supervisor::client_auth::{bearer_token, check_host, split_host_port, LOOPBACK_NAMES};
pub use oxe_supervisor::client_auth::{ct_eq, parse_key_file};

impl Access {
    /// `Origin` is same-site when its host is loopback (any port: the controller's own pages on
    /// 8092 are local) or an extra host; `null` and anything else is cross-site.
    fn origin_ok(&self, origin: &str) -> bool {
        let o = origin.trim();
        let Some(rest) = o
            .strip_prefix("http://")
            .or_else(|| o.strip_prefix("https://"))
        else {
            return false;
        };
        if rest.contains('/') || rest.contains('@') {
            return false;
        }
        let (name, port) = split_host_port(rest);
        if let Some(p) = port {
            if p.parse::<u16>().is_err() {
                return false;
            }
        }
        LOOPBACK_NAMES.contains(&name.as_str()) || self.extra_hosts.contains(&name)
    }

    /// Constant-time API key check returning `(matched, per_process_key_hash)`.
    /// When `self.keys` is empty, returns `(true, 0)`.
    fn matched_key_hash_inner(&self, headers: &HeaderMap) -> (bool, u64) {
        if self.keys.is_empty() {
            return (true, 0);
        }
        let bearer = headers
            .get_all("authorization")
            .iter()
            .filter_map(|v| v.to_str().ok())
            .filter_map(bearer_token);
        let xkey = headers.get_all("x-api-key").iter().map(|v| v.as_bytes());
        // check every (given, key) pair so the time does not depend on which key matched
        let mut ok = false;
        let mut matched_hash = 0u64;
        for g in bearer.chain(xkey) {
            for k in &self.keys {
                let m = ct_eq(g, k);
                let h = crate::workspace_sam::hash_api_key(k);
                let mask = (m as u64).wrapping_neg();
                matched_hash = (matched_hash & !mask) | (h & mask);
                ok |= m;
            }
        }
        (ok, matched_hash)
    }

    /// Per-process tenant hash for the matched API key (`0` when no API key is configured).
    pub fn api_key_hash(&self, headers: &HeaderMap) -> u64 {
        self.matched_key_hash_inner(headers).1
    }

    /// `Err((status, message))` when the request must be refused before routing.
    pub fn check(
        &self,
        method: &str,
        path: &str,
        headers: &HeaderMap,
    ) -> Result<(), (u16, &'static str)> {
        self.authorize(method, path, headers).map(|_| ())
    }

    fn authorize(
        &self,
        method: &str,
        path: &str,
        headers: &HeaderMap,
    ) -> Result<u64, (u16, &'static str)> {
        let hosts = headers.get_all("host").iter().map(|v| v.as_bytes());
        check_host(hosts, self.port, &self.extra_hosts).map_err(|message| (403, message))?;
        for o in headers.get_all("origin") {
            if !o.to_str().map(|o| self.origin_ok(o)).unwrap_or(false) {
                return Err((403, "cross-site requests are refused"));
            }
        }
        for s in headers.get_all("sec-fetch-site") {
            if s.as_bytes().eq_ignore_ascii_case(b"cross-site") {
                return Err((403, "cross-site requests are refused"));
            }
        }
        if method == "POST" && path == "/internal/hibernate" {
            let token = headers
                .get("authorization")
                .and_then(|h| h.to_str().ok())
                .and_then(bearer_token);
            // Only the first bearer can authorize hibernation. Do not
            // rescan other headers or let an X-Api-Key substitute for it.
            let t = token.ok_or((401, "Invalid API Key"))?;
            let valid = self.keys.iter().fold(false, |ok, k| ok | ct_eq(t, k));
            return valid
                .then(|| crate::workspace_sam::hash_api_key(t))
                .ok_or((401, "Invalid API Key"));
        }
        let (matched, hash) = self.matched_key_hash_inner(headers);
        if !matched {
            return Err((401, "Invalid API Key"));
        }
        Ok(hash)
    }
}

/// `X-Oxe-State-Policy` (LAN share): absent = the normal state handling; `ephemeral` = RAM-only,
/// request-scoped state for a request from another device (see `GenParams::ephemeral`). Read only
/// after [`Access::check`] passed (loopback listener, the per-launch key when one is set: in
/// production only the controller can send it, and the controller removes the header from client
/// input and sets it itself). Any other value, or the header twice, is refused rather than ignored.
pub fn state_policy(headers: &HeaderMap) -> Result<bool, &'static str> {
    let mut values = headers.get_all("x-oxe-state-policy").iter();
    let Some(v) = values.next() else {
        return Ok(false);
    };
    if values.next().is_some() {
        return Err("X-Oxe-State-Policy given more than once");
    }
    if v.as_bytes().eq_ignore_ascii_case(b"ephemeral") {
        Ok(true)
    } else {
        Err("X-Oxe-State-Policy must be \"ephemeral\"")
    }
}

/// v0.2.0 H4 `X-Oxe-Snapshot: keep` (client-neutral, see `service::Hints`). A hint: any other value,
/// or no header, is "no snapshot" (a server that lacks the hint ignores it the same way).
pub fn snapshot_keep(headers: &HeaderMap) -> bool {
    headers
        .get_all("x-oxe-snapshot")
        .iter()
        .any(|v| v.as_bytes().trim_ascii().eq_ignore_ascii_case(b"keep"))
}

/// v0.5.10 `X-Oxe-Mode: fast` (case-insensitive): opt into per-request near-lossless `:fast` decode.
pub fn fast_mode_header(headers: &HeaderMap) -> bool {
    oxe_mode_header(headers) == Some("fast")
}

/// v0.5.11 `X-Oxe-Mode` header parser (`turbo` | `fast` | `strict`, case-insensitive).
pub fn oxe_mode_header(headers: &HeaderMap) -> Option<&'static str> {
    let raw = headers
        .get_all("x-oxe-mode")
        .iter()
        .next_back()?
        .as_bytes()
        .trim_ascii();
    ["strict", "fast", "turbo"]
        .into_iter()
        .find(|m| raw.eq_ignore_ascii_case(m.as_bytes()))
}

/// Whether a `--host` bind address keeps the port on this machine: a loopback IP (`127.0.0.0/8`,
/// `::1`, also written `[::1]`) or the name `localhost`. Anything else (a LAN address, `0.0.0.0`,
/// `::`, or a host name that may resolve anywhere) exposes the port to other machines.
pub fn bind_is_loopback(host: &str) -> bool {
    let h = host.trim();
    if h.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let h = h
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .unwrap_or(h);
    h.parse::<std::net::IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

/// Audit S12: refuse to listen beyond loopback without an API key. The Host check only stops
/// DNS rebinding; it does not authenticate anyone, so an open LAN bind would serve every device.
pub fn check_bind(host: &str, has_key: bool) -> Result<(), String> {
    if has_key || bind_is_loopback(host) {
        return Ok(());
    }
    Err(format!(
        "--host {host} is not a loopback address and no API key is set; \
         give --api-key-file PATH (or OXE_API_KEY_FILE) or bind to 127.0.0.1"
    ))
}

/// Serve with the default access rules for the listener's port (no key).
pub async fn serve<E: Engine>(st: Arc<State<E>>, listener: TcpListener) -> std::io::Result<()> {
    let port = listener.local_addr()?.port();
    serve_with(
        st,
        listener,
        Access {
            port,
            ..Default::default()
        },
    )
    .await
}

/// `x-request-id` of a reply: `req_` and 32 lower-case hex digits, new for every request. The id
/// is for correlating a reply with a log line, never a secret, so it needs no CSPRNG crate
/// (see [`crate::api::random_hex`]). A client-sent `x-request-id` is not read.
pub fn request_id() -> String {
    format!("req_{}", crate::api::random_hex())
}

pub async fn serve_with<E: Engine>(
    st: Arc<State<E>>,
    listener: TcpListener,
    access: Access,
) -> std::io::Result<()> {
    // Trust the bound socket, never Host, the peer address or a zero hash alone.
    let loopback = listener.local_addr()?.ip().is_loopback();
    let access = Arc::new(access);
    loop {
        let (sock, _) = listener.accept().await?;
        let _ = sock.set_nodelay(true);
        let st = st.clone();
        let access = access.clone();
        tokio::spawn(async move {
            let svc = service_fn(move |req: Request<Incoming>| {
                let st = st.clone();
                let access = access.clone();
                async move {
                    let mut reply = answer(st, &access, loopback, req).await;
                    if let Ok(v) = hyper::header::HeaderValue::from_str(&request_id()) {
                        reply.headers_mut().insert("x-request-id", v);
                    }
                    Ok::<_, Infallible>(reply)
                }
            });
            let _ = hyper::server::conn::http1::Builder::new()
                .keep_alive(true)
                .serve_connection(TokioIo::new(sock), svc)
                .await;
        });
    }
}

/// Hold a shared directory lock through upload and admission. Once a
/// streaming response opens, its engine lease/work guard covers the rest.
/// The updater takes the exclusive lock before its final status probe.
pub struct Admission(Option<std::fs::File>);
static ADMISSIONS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn admissions() -> usize {
    ADMISSIONS.load(std::sync::atomic::Ordering::SeqCst)
}

impl Admission {
    fn lock_dir(dir: &std::path::Path) -> Option<Option<std::fs::File>> {
        let result = std::fs::File::open(dir).and_then(|f| {
            f.try_lock_shared().map_err(std::io::Error::from)?;
            Ok(f)
        });
        match result {
            Ok(f) => Some(Some(f)),
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => None,
            Err(e) => {
                static WARN: std::sync::Once = std::sync::Once::new();
                WARN.call_once(||eprintln!("update admission lock unavailable ({e}), continuing without filesystem coordination"));
                Some(None)
            }
        }
    }

    pub fn enter() -> Option<Self> {
        static BIN: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
        let dir = BIN.get_or_init(|| {
            let exe = std::env::current_exe().ok()?;
            let parent = exe.parent()?;
            if parent.ends_with("bin") {
                Some(parent.to_owned())
            } else if parent.parent()?.ends_with("lib/oxe") {
                Some(parent.ancestors().nth(3)?.join("bin"))
            } else {
                None
            }
        });
        let file = if let Some(dir) = dir {
            Self::lock_dir(dir)?
        } else {
            None
        };
        ADMISSIONS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Some(Self(file))
    }
}

impl Drop for Admission {
    fn drop(&mut self) {
        ADMISSIONS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        drop(self.0.take());
    }
}

/// One request, from the access checks to the reply (the caller adds `x-request-id`).
async fn answer<E: Engine>(
    st: Arc<State<E>>,
    access: &Access,
    loopback: bool,
    req: Request<Incoming>,
) -> Response<RBody> {
    let local_loopback = loopback && access.keys.is_empty();
    let method = req.method().as_str().to_string();
    let path = req.uri().path().to_string();
    let query = req.uri().query().unwrap_or("").to_string();
    let error = |code, msg: &str| {
        let body = if crate::anthropic::is_messages(&path) {
            crate::anthropic::error(code, msg)
        } else {
            crate::api::error_json(code, msg)
        };
        json_resp(code, &body)
    };
    let key_hash = match access.authorize(&method, &path, req.headers()) {
        Ok(h) => h,
        Err((code, msg)) => return error(code, msg),
    };
    if method == "GET" && path == "/metrics" {
        return Response::builder()
            .header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            .body(RBody::Full(Some(Bytes::from(
                st.metrics.render_with_memory(&st.elastic_report.load()),
            ))))
            .unwrap();
    }
    if method == "GET" && path == "/_control/v1/decisions" {
        if !loopback {
            return error(403, "loopback only");
        }
        let (code, value) = st.decisions.query(req.uri(), req.headers());
        return json_resp(code, &value);
    }
    let _admission = if method == "POST" {
        let Some(guard) = Admission::enter() else {
            return error(503, "server updating");
        };
        Some(guard)
    } else {
        None
    };
    if method == "POST" && path == "/internal/hibernate" {
        if !loopback {
            return json_resp(403, &crate::api::error_json(403, "loopback only"));
        }
        st.preempt_idle();
        let result = tokio::task::spawn_blocking(move || {
            let mut w = st.lock_worker();
            if st.work.load(std::sync::atomic::Ordering::Acquire) != 0 {
                return Err(409);
            }
            if !w.engine.hibernate() {
                return Err(501);
            }
            Ok(w.engine.n_past())
        })
        .await;
        return match result {
            Ok(Ok(n)) => json_resp(200, &serde_json::json!({"status":"hibernated","cache_n":n})),
            other => {
                let code = other.ok().and_then(Result::err).unwrap_or(500);
                json_resp(code, &crate::api::error_json(code, "hibernate unavailable"))
            }
        };
    }
    if method == "OPTIONS" {
        // no CORS: a browser preflight from another site fails here
        return Response::builder()
            .status(204)
            .header("Allow", "GET, POST, OPTIONS")
            .body(RBody::Full(None))
            .unwrap();
    }
    // LAN share: the controller's state policy for a request from another device
    let ephemeral = match state_policy(req.headers()) {
        Ok(e) => e,
        Err(msg) => return error(400, msg),
    };
    // CACHE-PERFECT: the controller's session hint (a hint, never a cache key)
    let session = req
        .headers()
        .get("x-oxe-session")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.chars().take(128).collect::<String>())
        .filter(|s| !s.is_empty());
    // v0.1.3 CACHE-DEEP: the controller's turn label (chat | compaction | post-compaction);
    // places checkpoints only (the compaction cut), never a cache key
    let turn_kind = req
        .headers()
        .get("x-oxe-turn-kind")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.chars().take(64).collect::<String>())
        .filter(|s| !s.is_empty());
    // v0.2.0 H4: the client's snapshot hint & v0.5.10/v0.5.11 X-Oxe-Mode: fast|turbo
    let mode_hdr = oxe_mode_header(req.headers());
    let hints = crate::service::Hints {
        snapshot_keep: snapshot_keep(req.headers()),
        fast_mode: mode_hdr == Some("fast"),
    };
    let tenant = if local_loopback {
        Tenant::LocalLoopback
    } else {
        Tenant::KeyHash(key_hash)
    };
    let capacity = body_capacity(
        req.headers()
            .get(hyper::header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok()),
    );
    let digest = (st.memo.is_some()
        && !ephemeral
        && method == "POST"
        && matches!(
            path.as_str(),
            "/completion"
                | "/completions"
                | "/v1/completions"
                | "/v1/chat/completions"
                | "/chat/completions"
                | "/v1/messages"
                | "/v1/responses"
                | "/responses"
        ))
    .then(|| crate::memo::request(req.headers(), &path, &query, local_loopback));
    let body = match collect(req.into_body(), capacity).await {
        Ok(b) => b,
        Err(e) => return error(400, &e),
    };
    let digest = digest.map(|mut h| {
        h.update(&(body.len() as u64).to_le_bytes());
        h.update(&body);
        h
    });
    let special = if method == "POST"
        && path == "/v1/messages"
        && !ephemeral
        && !hints.snapshot_keep
        && turn_kind.is_none()
        && routing_match(&body, true)
    {
        crate::anthropic::cached(st.clone(), &body, session.as_deref(), tenant, mode_hdr).await
    } else if method == "POST"
        && matches!(
            path.as_str(),
            "/v1/chat/completions" | "/chat/completions" | "/completion" | "/completions"
        )
        && schema_request(&body)
    {
        try_handle_json_schema_request(
            st.clone(),
            &path,
            &body,
            session.clone(),
            ephemeral,
            mode_hdr,
            tenant,
            hints.snapshot_keep,
            turn_kind.as_deref(),
            digest.clone(),
        )
        .await
    } else {
        None
    };
    if let Some(reply) = special {
        return render_reply(reply);
    }
    render_reply(
        handle_for_tenant(
            st, &method, &path, &query, &body, session, turn_kind, ephemeral, hints, tenant,
            mode_hdr, digest,
        )
        .await,
    )
}

fn render_reply(reply: Reply) -> Response<RBody> {
    match reply {
        Reply::Json(code, v) => json_resp(code, &v),
        Reply::Stream(rx) => Response::builder()
            .status(200)
            .header("Content-Type", "text/event-stream")
            .header("Cache-Control", "no-cache")
            .body(RBody::Chan(rx))
            .unwrap(),
    }
}

/// Tokenize a `/completion` prompt (`string`, token-ID array, or mixed array — identical to
/// `service::State::tokenize_prompt` + `check_tokens`).
fn tokenize_completion_prompt<E: Engine>(
    st: &State<E>,
    p: &serde_json::Value,
    add_special: bool,
) -> Result<(Vec<tokenizer::Token>, String), String> {
    let toks = st.tokenize_prompt(p, add_special)?;
    st.check_tokens(&toks)?;
    let prompt_text = match p {
        serde_json::Value::String(s) => s.clone(),
        _ => st.tok.decode(&toks, true),
    };
    Ok((toks, prompt_text))
}

/// Run structured-output generation on a blocking thread with full cancellation & lifecycle parity
/// (`DropCancel` on client disconnect, `st.begin_work()`, `st.preload` preemption, `st.fair`
/// slicing, and `st.running` registration for SIGTERM shutdown cancellation).
pub(crate) async fn run_structured_blocking<E: Engine, F>(
    st: Arc<State<E>>,
    work: Arc<crate::service::WorkGuard>,
    prompt: Vec<tokenizer::Token>,
    mut gp: crate::generate::GenParams,
    mut on_partial: F,
) -> Result<crate::generate::GenResult, crate::generate::GenError>
where
    F: FnMut(crate::generate::Partial) -> bool + Send + 'static,
{
    use std::sync::atomic::{AtomicBool, Ordering};
    let clock = oxe_core::receipt::RequestClock::start();
    let queued = std::time::Instant::now();
    struct DropCancel(Arc<AtomicBool>, bool);
    impl Drop for DropCancel {
        fn drop(&mut self) {
            if !self.1 {
                self.0.store(true, Ordering::Relaxed);
            }
        }
    }
    let flag = gp
        .cancel
        .get_or_insert_with(|| Arc::new(AtomicBool::new(false)))
        .clone();
    let mut guard = DropCancel(flag, false);
    if let Some(f) = st.preload.lock().unwrap().take() {
        f.store(true, Ordering::SeqCst);
    }
    let owner = st.clone();
    let r = tokio::task::spawn_blocking(move || {
        let _work = work;
        let mut gp = gp;
        if st.fair.quantum().is_some() {
            let r = crate::fair::run_sliced(&st, &prompt, &mut gp, queued, &mut on_partial);
            if r.as_ref()
                .is_ok_and(|r| r.timings.resume_src != "cold" && r.timings.preload_ms.is_some())
            {
                *st.preload_status.lock().unwrap() = serde_json::json!({"status": "used"});
            }
            return r;
        }
        let mut w = st.lock_worker();
        if gp.cancelled() {
            return Err(crate::generate::GenError::Cancelled);
        }
        gp.queue_ms = crate::generate::ms_since(queued);
        let flag = gp.cancel.get_or_insert_with(Default::default).clone();
        crate::service::register_running(&st.running, &st.shutting_down, flag)?;
        struct ClearRunning<'a>(&'a std::sync::Mutex<Option<Arc<AtomicBool>>>);
        impl Drop for ClearRunning<'_> {
            fn drop(&mut self) {
                *self.0.lock().unwrap_or_else(|p| p.into_inner()) = None;
            }
        }
        let r = {
            let _running = ClearRunning(&st.running);
            let _slot = st.enter_slot(&gp);
            w.generate(&st.tok, &prompt, &gp, &mut on_partial)
        };
        if w.last_resume.0 != "cold" && r.as_ref().is_ok_and(|r| r.timings.preload_ms.is_some()) {
            *st.preload_status.lock().unwrap() = serde_json::json!({"status": "used"});
        }
        r
    })
    .await
    .unwrap_or_else(|e| {
        Err(crate::generate::GenError::Engine(
            crate::engine::EngineError(format!("worker panicked: {e}")),
        ))
    });
    guard.1 = true;
    if let Ok(result) = &r {
        crate::decision::record_text(&owner, &result.timings, clock, false);
    }
    r
}

/// Attach per-token logprobs onto a streamed OpenAI `chat.completion.chunk` (identical to
/// `service::attach_logprobs`).
fn attach_chat_logprobs(
    chunk: &mut serde_json::Value,
    probs: &[crate::generate::TokenProbs],
    post_sampling: bool,
) {
    if probs.is_empty() {
        return;
    }
    if let Some(c) = chunk
        .pointer_mut("/choices/0")
        .and_then(serde_json::Value::as_object_mut)
    {
        c.insert(
            "logprobs".into(),
            serde_json::json!({"content": crate::api::probs_json(probs, post_sampling)}),
        );
    }
}

/// Format a non-cancellation generation error as an OpenAI error JSON object (identical to
/// `service::gen_error_json`).
pub(crate) fn structured_gen_error_json(e: crate::generate::GenError) -> serde_json::Value {
    match e {
        crate::generate::GenError::ExceedContext(np, nc) => crate::api::exceed_context_json(np, nc),
        crate::generate::GenError::Engine(m) => crate::api::error_json(500, &m.0),
        crate::generate::GenError::Cancelled => crate::api::error_json(500, "cancelled"),
    }
}

/// Read only structural delimiters and small routing strings. The service still
/// owns validation. Last duplicate key wins, just as for serde_json::Value.
/// Never allocate a prompt or descend recursively on this path.
fn schema_request(body: &[u8]) -> bool {
    routing_match(body, false)
}
fn routing_match(body: &[u8], cache_control: bool) -> bool {
    fn matches_string(quoted: &[u8], wanted: &str) -> bool {
        let raw = &quoted[1..quoted.len() - 1];
        raw == wanted.as_bytes()
            || (raw.len() <= wanted.len() * 6
                && raw.contains(&b'\\')
                && serde_json::from_slice::<String>(quoted).is_ok_and(|s| s == wanted))
    }
    let mut depth = 0usize;
    let (mut format, mut kind, mut schema) = (false, false, false);
    let mut i = 0;
    while i < body.len() {
        let byte = body[i];
        i += 1;
        match byte {
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth = depth.saturating_sub(1),
            b'"' => {
                let start = i;
                while i < body.len() && body[i] != b'"' {
                    i += 1 + usize::from(body[i] == b'\\');
                }
                if i >= body.len() {
                    return false;
                }
                let raw = &body[start - 1..=i];
                i += 1;
                if !cache_control && depth > 2 {
                    continue;
                }
                while body.get(i).is_some_and(u8::is_ascii_whitespace) {
                    i += 1
                }
                if body.get(i) == Some(&b':') {
                    if cache_control {
                        if matches_string(raw, "cache_control") {
                            return true;
                        }
                        continue;
                    }
                    if depth == 1 {
                        format = matches_string(raw, "response_format");
                        kind = false;
                        if format {
                            schema = false;
                        }
                    } else if depth == 2 && format {
                        kind = matches_string(raw, "type");
                        if kind {
                            schema = false;
                        }
                    }
                } else if !cache_control && depth == 2 && kind {
                    schema = matches_string(raw, "json_schema");
                }
            }
            _ => {}
        }
    }
    schema
}

/// Handle OpenAI `response_format: { "type": "json_schema", "json_schema": { "schema": ... } }`
/// requests using the exact deterministic JSON Schema fast-forward engine (`crate::json_ff`),
/// while leaving all other requests (`text`, `json_object`, `grammar`, etc.) on the standard
/// `service` path untouched.
#[allow(clippy::too_many_arguments)]
async fn try_handle_json_schema_request<E: Engine>(
    st: Arc<State<E>>,
    path: &str,
    body: &[u8],
    session: Option<String>,
    ephemeral: bool,
    header_mode: Option<&str>,
    tenant: Tenant,
    snapshot_keep: bool,
    turn_kind: Option<&str>,
    digest: Option<crate::prefix_store::Sha256>,
) -> Option<Reply> {
    let b: serde_json::Value = serde_json::from_slice(body).ok()?;
    let rf = b.get("response_format")?;
    let rf_type = rf
        .as_object()
        .and_then(|o| o.get("type"))
        .and_then(serde_json::Value::as_str)?;
    if rf_type != "json_schema" {
        return None;
    }

    let is_chat = matches!(path, "/v1/chat/completions" | "/chat/completions");
    let choices = if is_chat {
        match crate::api::check_n(&b) {
            Ok(n) => n,
            Err(j) => return Some(Reply::Json(400, j)),
        }
    } else {
        1
    };
    let schema = match crate::json_ff::parse_response_format(rf) {
        Ok(Some(s)) => Arc::new(s),
        Ok(None) => return None,
        Err(msg) => return Some(Reply::Json(400, crate::api::error_json(400, &msg))),
    };
    let mut gp = match crate::api::gen_params(&b, is_chat) {
        Ok(g) => g,
        Err(msg) => return Some(Reply::Json(400, crate::api::error_json(400, &msg))),
    };
    if !crate::api::has_length_field(&b) {
        gp.n_predict = st.default_max_tokens;
    }
    gp.json_schema = Some(schema);
    if gp.thinking_budget.is_some() {
        return Some(Reply::Json(
            400,
            crate::api::error_json(
                400,
                "thinking_budget is not supported with json_schema response_format",
            ),
        ));
    }
    if let Some(ff) = b.get("json_ff").and_then(serde_json::Value::as_bool) {
        gp.json_ff = ff;
    }
    let (fast_mode, model) = st.resolve_request_mode(&b, header_mode);
    gp.fast_mode = fast_mode;
    gp.ephemeral = ephemeral || gp.verify || gp.token_heal;
    gp.cache_prompt &= st.prompt_cache;
    gp.sam_scope = tenant.scope(&st, session.as_deref(), gp.ephemeral);
    if let Some(scope) = &mut gp.sam_scope {
        scope.key.mode = fast_mode.as_str();
    }
    let snapshot_keep = snapshot_keep && !gp.ephemeral;
    if !gp.ephemeral {
        gp.session.clone_from(&session);
    }
    let ephemeral = gp.ephemeral;
    gp.snap_keep = snapshot_keep;
    gp.turn_kind = turn_kind
        .map(crate::service::ledger_label)
        .filter(|k| !k.is_empty());
    let (prompt, prompt_text) = if is_chat {
        match st.structured_prompt(&b, &mut gp) {
            Ok(pair) => pair,
            Err(reply) => return Some(reply),
        }
    } else {
        let prompt_json = b
            .get("prompt")
            .cloned()
            .unwrap_or(serde_json::Value::String(String::new()));
        match tokenize_completion_prompt(&st, &prompt_json, true) {
            Ok(pair) => pair,
            Err(msg) => return Some(Reply::Json(400, crate::api::error_json(400, &msg))),
        }
    };

    if !is_chat {
        gp.snap_at = snapshot_keep.then_some(prompt.len());
    }
    if let Err(msg) = gp.check_exactness(prompt.len()) {
        return Some(Reply::Json(400, crate::api::error_json(400, msg)));
    }
    if prompt.len() >= st.n_ctx {
        return Some(Reply::Json(
            400,
            crate::api::exceed_context_json(prompt.len(), st.n_ctx),
        ));
    }

    st.interrupt_future_turn(true);
    let req_no = st.preempt_idle();
    gp.req_no = Some(req_no);

    let stream = b
        .get("stream")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let include_usage = b
        .pointer("/stream_options/include_usage")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let post = b
        .get("post_sampling_probs")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let return_tokens = b
        .get("return_tokens")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let fingerprint = st.cfg.fingerprint.clone();

    if choices > 1 {
        let meta = crate::api::ChatMeta {
            id: format!("chatcmpl-{}", crate::api::random_hex()),
            model,
            created: crate::api::now_secs(),
            fingerprint,
        };
        let probs = gp.n_probs > 0;
        let reply = crate::service::run_choices(&st, prompt, gp, choices, |r| {
            let msg = chat::ChatMsg {
                content: r.text.clone(),
                ..Default::default()
            };
            Ok(crate::api::chat_response(&meta, &msg, r, probs, post))
        })
        .await;
        if !ephemeral && matches!(reply, Reply::Json(200, _)) {
            crate::service::spawn_persist(&st, session, req_no);
        }
        return Some(reply);
    }
    if !stream {
        let res = crate::service::run_final(&st, prompt, gp.clone(), digest).await;
        return Some(match res {
            Ok(r) => {
                if !ephemeral && r.timings.resume_src != "memo" {
                    crate::service::spawn_persist(&st, session, req_no);
                }
                if is_chat {
                    let meta = crate::api::ChatMeta {
                        id: format!("chatcmpl-{}", crate::api::random_hex()),
                        model,
                        created: crate::api::now_secs(),
                        fingerprint,
                    };
                    let msg = chat::ChatMsg {
                        content: r.text.clone(),
                        ..Default::default()
                    };
                    let mut resp = crate::api::chat_response(&meta, &msg, &r, gp.n_probs > 0, post);
                    if r.timings.json_ff_tokens > 0 {
                        resp["timings"]["json_ff_tokens"] =
                            serde_json::json!(r.timings.json_ff_tokens);
                        resp["timings"]["json_ff_jumps"] =
                            serde_json::json!(r.timings.json_ff_jumps);
                    }
                    Reply::Json(200, resp)
                } else {
                    let mut resp = crate::api::completion_final(
                        &model,
                        &prompt_text,
                        &r,
                        false,
                        &gp,
                        return_tokens,
                        post,
                    );
                    if r.timings.json_ff_tokens > 0 {
                        resp["timings"]["json_ff_tokens"] =
                            serde_json::json!(r.timings.json_ff_tokens);
                        resp["timings"]["json_ff_jumps"] =
                            serde_json::json!(r.timings.json_ff_jumps);
                    }
                    Reply::Json(200, resp)
                }
            }
            Err(crate::generate::GenError::ExceedContext(np, nc)) => {
                Reply::Json(400, crate::api::exceed_context_json(np, nc))
            }
            Err(crate::generate::GenError::Cancelled) => {
                Reply::Json(499, crate::api::error_json(499, "request cancelled"))
            }
            Err(e) => Reply::Json(500, structured_gen_error_json(e)),
        });
    }

    let work = Arc::new(st.begin_work());
    let (tx, rx) = mpsc::channel::<String>(256);
    let cancel_guard = crate::service::cancel_on_close(&mut gp, &tx);
    let progress = Arc::new(crate::generate::Progress::default());
    gp.progress = Some(progress.clone());
    crate::service::spawn_keepalive(&tx, progress.clone(), st.sse_keepalive);

    let meta = crate::api::ChatMeta {
        id: format!("chatcmpl-{}", crate::api::random_hex()),
        model: model.clone(),
        created: crate::api::now_secs(),
        fingerprint,
    };
    let fast_sse = crate::api::ChatChunkFast::new(&meta);
    let n_prompt = prompt.len();
    let stall = st.stream_stall;
    tokio::spawn(async move {
        let _cancel_guard = cancel_guard;
        if is_chat
            && !matches!(
                tokio::time::timeout(stall, tx.send(fast_sse.sse_role_chunk())).await,
                Ok(Ok(()))
            )
        {
            return;
        }
        let tx2 = tx.clone();
        let fast_sse2 = crate::api::ChatChunkFast::new(&meta);
        let meta_cb = crate::api::ChatMeta {
            id: meta.id.clone(),
            model: meta.model.clone(),
            created: meta.created,
            fingerprint: meta.fingerprint.clone(),
        };
        let want_logprobs = gp.n_probs > 0;
        let probs_sent = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let probs_sent2 = probs_sent.clone();
        let sent = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let bytes = sent.clone();
        let res =
            run_structured_blocking(st.clone(), work.clone(), prompt, gp.clone(), move |part| {
                progress
                    .decoding
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                if part.text.is_empty() && part.probs.is_empty() {
                    return true;
                }
                bytes.fetch_add(part.text.len(), std::sync::atomic::Ordering::Relaxed);
                probs_sent2.fetch_add(part.probs.len(), std::sync::atomic::Ordering::Relaxed);
                let frame = if is_chat {
                    if want_logprobs && !part.probs.is_empty() {
                        let mut chunk = crate::api::chat_chunk(
                            &meta_cb,
                            serde_json::json!({"content": part.text}),
                            None,
                        );
                        attach_chat_logprobs(&mut chunk, &part.probs, post);
                        format!("data: {}\n\n", serde_json::to_string(&chunk).unwrap())
                    } else {
                        fast_sse2.sse_text_delta("", &part.text)
                    }
                } else {
                    let j = crate::api::completion_partial(
                        &part.text,
                        part.n_decoded,
                        n_prompt,
                        &part.probs,
                        post,
                    );
                    format!("data: {}\n\n", serde_json::to_string(&j).unwrap())
                };
                crate::service::send_frame(&tx2, frame, stall)
            })
            .await;
        match res {
            Ok(r) => {
                if !ephemeral && r.timings.resume_src != "memo" {
                    crate::service::spawn_persist(&st, session, req_no);
                }
                let sent_n = probs_sent
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .min(r.probs.len());
                let tail = r
                    .text
                    .get(sent.load(std::sync::atomic::Ordering::Relaxed)..)
                    .unwrap_or_default();
                if !tail.is_empty() {
                    let delta = if is_chat {
                        fast_sse.sse_text_delta("", tail)
                    } else {
                        crate::api::sse(&crate::api::completion_partial(
                            tail,
                            r.n_decoded,
                            n_prompt,
                            &[],
                            post,
                        ))
                    };
                    if !matches!(
                        tokio::time::timeout(stall, tx.send(delta)).await,
                        Ok(Ok(()))
                    ) {
                        return;
                    }
                }
                let final_frame = if is_chat {
                    let mut fin = crate::api::chat_chunk(
                        &meta,
                        serde_json::json!({}),
                        Some(crate::api::finish_reason(r.stop, false)),
                    );
                    if want_logprobs && sent_n < r.probs.len() {
                        attach_chat_logprobs(&mut fin, &r.probs[sent_n..], post);
                    }
                    if include_usage {
                        let usage = crate::api::chat_usage_chunk(&meta, &r);
                        format!(
                            "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                            serde_json::to_string(&fin).unwrap(),
                            serde_json::to_string(&usage).unwrap()
                        )
                    } else {
                        format!(
                            "data: {}\n\ndata: [DONE]\n\n",
                            serde_json::to_string(&fin).unwrap()
                        )
                    }
                } else {
                    let mut fin = crate::api::completion_final(
                        &model,
                        &prompt_text,
                        &r,
                        true,
                        &gp,
                        return_tokens,
                        post,
                    );
                    if sent_n < r.probs.len() {
                        fin["completion_probabilities"] =
                            crate::api::probs_json(&r.probs[sent_n..], post);
                    }
                    format!("data: {}\n\n", serde_json::to_string(&fin).unwrap())
                };
                let _ = tokio::time::timeout(stall, tx.send(final_frame)).await;
            }
            Err(crate::generate::GenError::Cancelled) => {}
            Err(e) => {
                let err_frame = format!(
                    "data: {}\n\n",
                    serde_json::to_string(&structured_gen_error_json(e)).unwrap()
                );
                let _ = tokio::time::timeout(stall, tx.send(err_frame)).await;
            }
        }
    });
    Some(Reply::Stream(rx))
}

#[test]
fn hibernate_requires_configured_bearer_even_on_open_listener() {
    let mut headers = HeaderMap::new();
    headers.insert("host", "127.0.0.1:8090".parse().unwrap());
    let mut access = Access {
        port: 8090,
        ..Default::default()
    };
    let check =
        |access: &Access, headers: &HeaderMap| access.check("POST", "/internal/hibernate", headers);
    assert!(check(&access, &headers).is_err());
    headers.insert("authorization", "Bearer child".parse().unwrap());
    assert!(check(&access, &headers).is_err());
    access.keys.push(b"child".to_vec());
    assert!(check(&access, &headers).is_ok());
    headers.insert("authorization", "Bearer wrong".parse().unwrap());
    headers.insert("x-api-key", "child".parse().unwrap());
    assert!(check(&access, &headers).is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn structured_stream_registers_work_and_sends_prefill_keepalives() {
    use std::time::Duration;
    let st =
        crate::tests_long_append::slow_state(Duration::from_millis(2), Duration::from_millis(1));
    st.lock_worker().engine.decode_sleep = Duration::from_millis(10);
    let body = serde_json::json!({
        "messages": [{"role":"user","content":"hi"}],
        "stream": true, "max_tokens": 8,
        "response_format": {"type":"json_schema","json_schema":{"schema":{"type":"string"}}}
    });
    let Some(Reply::Stream(mut rx)) = try_handle_json_schema_request(
        st.clone(),
        "/v1/chat/completions",
        &serde_json::to_vec(&body).unwrap(),
        None,
        false,
        None,
        Tenant::KeyHash(1),
        false,
        None,
        None,
    )
    .await
    else {
        panic!("expected a structured stream")
    };
    assert_eq!(st.work.load(std::sync::atomic::Ordering::SeqCst), 1);
    let mut keepalive = false;
    let mut decoded = false;
    while let Some(frame) = rx.recv().await {
        if frame.starts_with(": ") {
            assert!(
                !decoded,
                "structured stream sent a keepalive after decode: {frame}"
            );
            keepalive = true;
        } else if let Some(json) = frame.strip_prefix("data: ") {
            decoded |= serde_json::from_str::<serde_json::Value>(json).is_ok_and(|value| {
                value
                    .pointer("/choices/0/delta/content")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|text| !text.is_empty())
            });
        }
    }
    assert!(keepalive, "structured stream sent no prefill keepalive");
    assert!(decoded, "structured stream sent no decoded content");
    assert_eq!(st.work.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn structured_requests_schedule_persistence_only_for_live_sessions() {
    use std::time::Duration;
    for (stream, ephemeral) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut st = crate::tests_long_append::slow_state(Duration::ZERO, Duration::ZERO);
        Arc::get_mut(&mut st).unwrap().state_cache = true;
        let body = serde_json::json!({
            "prompt": "hello",
            "max_tokens": 8,
            "stream": stream,
            "response_format": {"type":"json_schema","json_schema":{"schema":{"type":"string"}}}
        });
        let reply = try_handle_json_schema_request(
            st.clone(),
            "/v1/completions",
            &serde_json::to_vec(&body).unwrap(),
            Some("structured-test".into()),
            ephemeral,
            None,
            Tenant::KeyHash(1),
            false,
            None,
            None,
        )
        .await;
        match reply {
            Some(Reply::Json(200, _)) if !stream => {}
            Some(Reply::Stream(mut rx)) if stream => while rx.recv().await.is_some() {},
            Some(Reply::Json(status, body)) => {
                panic!("structured request failed ({status}): {body}")
            }
            _ => panic!("unexpected structured response"),
        }
        assert_eq!(st.persist.lock().unwrap().is_some(), !ephemeral);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn structured_token_healing_is_a_bad_request() {
    let st =
        crate::tests_long_append::slow_state(std::time::Duration::ZERO, std::time::Duration::ZERO);
    let body = serde_json::json!({
        "prompt":"hello", "token_heal":true,
        "response_format":{"type":"json_schema","json_schema":{"schema":{"type":"string"}}}
    });
    let reply = try_handle_json_schema_request(
        st.clone(),
        "/v1/completions",
        &serde_json::to_vec(&body).unwrap(),
        None,
        false,
        None,
        Tenant::KeyHash(1),
        false,
        None,
        None,
    )
    .await;
    assert!(matches!(reply, Some(Reply::Json(400, _))));
    assert_eq!(st.work.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[test]
fn schema_routing_matches_dom() {
    for body in [
        r#"{"messages":[{"response_format":{"type":"json_schema"}}]}"#,
        r#"{"prompt":"\"response_format\":{\"type\":\"json_schema\"}"}"#,
        r#"{"response_f\u006frmat":{"t\u0079pe":"json_\u0073chema","schema":{"type":"number"}}}"#,
        r#"{"response_format":{"type":"json_schema","type":null}}"#,
        r#"{"response_format":{"type":"json_schema"},"response_format":{"type":"text"}}"#,
        r#"{"response_format":{"schema":{"type":"text"},"type" : "json_schema"},"prompt":"hello"}"#,
        r#"{"response_format":{"type":"json_object"}}"#,
    ] {
        let v: serde_json::Value = serde_json::from_str(body).unwrap();
        assert_eq!(
            schema_request(body.as_bytes()),
            v["response_format"]["type"] == "json_schema",
            "{body}"
        );
    }
}

#[test]
fn tenant_matches_last_valid_header() {
    let a = Access {
        port: 8888,
        keys: vec![b"first".to_vec(), b"second".to_vec()],
        extra_hosts: vec![],
    };
    let mut headers = HeaderMap::new();
    headers.insert("host", "localhost:8888".parse().unwrap());
    headers.append("authorization", "Bearer first".parse().unwrap());
    headers.append("x-api-key", "second".parse().unwrap());
    headers.append("x-api-key", "wrong".parse().unwrap());
    assert_eq!(
        a.authorize("POST", "/completion", &headers),
        Ok(crate::workspace_sam::hash_api_key(b"second"))
    );
    headers.insert("authorization", "Bearer invalid".parse().unwrap());
    assert!(a
        .authorize("POST", "/internal/hibernate", &headers)
        .is_err());
    headers.remove("x-api-key");
    assert!(a.authorize("POST", "/completion", &headers).is_err());
}

#[test]
fn admission_distinguishes_contention_from_open_failure() {
    let d = tempfile::tempdir().unwrap();
    assert!(matches!(
        Admission::lock_dir(&d.path().join("missing")),
        Some(None)
    ));
    let f = std::fs::File::open(d.path()).unwrap();
    f.try_lock().unwrap();
    assert!(Admission::lock_dir(d.path()).is_none());
    drop(f);
    assert!(matches!(Admission::lock_dir(d.path()), Some(Some(_))));
}
#[test]
fn cache_routing_checks_only_keys() {
    assert!(!routing_match(
        br#"{"text":"cache_control \u0061 \n \""}"#,
        true
    ));
    assert!(routing_match(
        br#"{"messages":[{"cache_\u0063ontrol":{}}]}"#,
        true
    ));
    assert!(routing_match(br#"{"cache_control":{}}"#, true));
}
#[test]
fn last_mode_header_wins() {
    let mut h = HeaderMap::new();
    for m in ["turbo", "fast", "strict", "fast"] {
        h.append("x-oxe-mode", m.parse().unwrap());
        assert_eq!(oxe_mode_header(&h), Some(m));
    }
}

#[tokio::test]
async fn schema_requires_chat_template_and_formats_engine_errors() {
    let mut st =
        crate::tests_long_append::slow_state(std::time::Duration::ZERO, std::time::Duration::ZERO);
    Arc::get_mut(&mut st).unwrap().tmpl = None;
    let body = serde_json::json!({"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"string"}}}});
    let reply = try_handle_json_schema_request(
        st,
        "/chat/completions",
        &serde_json::to_vec(&body).unwrap(),
        None,
        false,
        None,
        Tenant::KeyHash(1),
        false,
        None,
        None,
    )
    .await;
    let Some(Reply::Json(500, error)) = reply else {
        panic!("expected missing template error")
    };
    assert_eq!(error["error"]["message"], "model has no chat template");
    let engine = crate::generate::GenError::Engine(crate::engine::EngineError("bad input".into()));
    assert_eq!(
        structured_gen_error_json(engine)["error"]["message"],
        "bad input"
    );
}
