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
use crate::service::{handle_hints_with_key_and_mode, Reply, State};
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

const LOOPBACK_NAMES: [&str; 3] = ["127.0.0.1", "localhost", "[::1]"];

/// Split `name[:port]` (IPv6 in brackets) into a lower-case name and the port text.
fn split_host_port(h: &str) -> (String, Option<&str>) {
    let h = h.trim();
    let (name, port) = if h.starts_with('[') {
        match h.find(']') {
            Some(e) => (&h[..=e], h[e + 1..].strip_prefix(':')),
            None => (h, None),
        }
    } else {
        match h.rsplit_once(':') {
            Some((n, p)) => (n, Some(p)),
            None => (h, None),
        }
    };
    (name.to_ascii_lowercase(), port)
}

/// Constant-time byte comparison (the length is not secret; the content is).
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut d = 0u8;
    for i in 0..a.len().max(b.len()) {
        d |= a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0xff);
    }
    std::hint::black_box(d) == 0 && a.len() == b.len()
}

impl Access {
    fn host_ok(&self, host: &str) -> bool {
        let (name, port) = split_host_port(host);
        let port_ok = match port {
            Some(p) => p.parse::<u16>().ok() == Some(self.port),
            None => self.port == 80,
        };
        port_ok && (LOOPBACK_NAMES.contains(&name.as_str()) || self.extra_hosts.contains(&name))
    }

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

    fn key_ok(&self, headers: &HeaderMap) -> bool {
        self.matched_key_hash_inner(headers).0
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
            .filter_map(|v| {
                let (scheme, tok) = v.trim().split_once(' ')?;
                scheme
                    .eq_ignore_ascii_case("bearer")
                    .then(|| tok.trim().as_bytes().to_vec())
            });
        let xkey = headers
            .get_all("x-api-key")
            .iter()
            .map(|v| v.as_bytes().to_vec());
        let given: Vec<Vec<u8>> = bearer.chain(xkey).collect();
        // check every (given, key) pair so the time does not depend on which key matched
        let mut ok = false;
        let mut matched_hash = 0u64;
        for g in &given {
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
        let hosts: Vec<&[u8]> = headers
            .get_all("host")
            .iter()
            .map(|v| v.as_bytes())
            .collect();
        if hosts.len() > 1 {
            return Err((403, "more than one Host header"));
        }
        if let Some(h) = hosts.first() {
            match std::str::from_utf8(h) {
                Ok(h) if self.host_ok(h) => {}
                _ => return Err((403, "Host is not this loopback server (use 127.0.0.1, localhost or [::1] with the server port)")),
            }
        }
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
        let _ = (method, path);
        if !self.keys.is_empty() && !self.key_ok(headers) {
            return Err((401, "Invalid API Key"));
        }
        Ok(())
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
    headers
        .get_all("x-oxe-mode")
        .iter()
        .any(|v| v.as_bytes().trim_ascii().eq_ignore_ascii_case(b"fast"))
}

/// v0.5.11 `X-Oxe-Mode` header parser (`turbo` | `fast` | `strict`, case-insensitive).
pub fn oxe_mode_header(headers: &HeaderMap) -> Option<&'static str> {
    let mut out = None;
    for v in headers.get_all("x-oxe-mode") {
        let b = v.as_bytes().trim_ascii();
        if b.eq_ignore_ascii_case(b"turbo") {
            return Some("turbo");
        } else if b.eq_ignore_ascii_case(b"fast") {
            out = Some("fast");
        } else if b.eq_ignore_ascii_case(b"strict") && out.is_none() {
            out = Some("strict");
        }
    }
    out
}

/// Parse an API key file (llama-server's `--api-key-file` format): every non-empty line,
/// whitespace trimmed, is a key. An empty result is an error (fail closed).
pub fn parse_key_file(text: &str) -> Result<Vec<Vec<u8>>, String> {
    let keys: Vec<Vec<u8>> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| l.as_bytes().to_vec())
        .collect();
    if keys.is_empty() {
        return Err("API key file holds no key".into());
    }
    Ok(keys)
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
                    let mut reply = answer(st, &access, req).await;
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

/// One request, from the access checks to the reply (the caller adds `x-request-id`).
async fn answer<E: Engine>(
    st: Arc<State<E>>,
    access: &Access,
    req: Request<Incoming>,
) -> Response<RBody> {
    let method = req.method().as_str().to_string();
    let path = req.uri().path().to_string();
    let query = req.uri().query().unwrap_or("").to_string();
    if let Err((code, msg)) = access.check(&method, &path, req.headers()) {
        return json_resp(code, &crate::api::error_json(code, msg));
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
        Err(msg) => return json_resp(400, &crate::api::error_json(400, msg)),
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
    let api_key_hash = access.api_key_hash(req.headers());
    let capacity = body_capacity(
        req.headers()
            .get(hyper::header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok()),
    );
    let body = match collect(req.into_body(), capacity).await {
        Ok(b) => b,
        Err(e) => return json_resp(400, &crate::api::error_json(400, &e)),
    };
    if method == "POST" && (path == "/v1/chat/completions" || path == "/completion") {
        if let Some(reply) =
            try_handle_json_schema_request(st.clone(), &path, &body, session.clone(), ephemeral)
                .await
        {
            return match reply {
                Reply::Json(code, v) => json_resp(code, &v),
                Reply::Stream(rx) => Response::builder()
                    .status(200)
                    .header("Content-Type", "text/event-stream")
                    .header("Cache-Control", "no-cache")
                    .body(RBody::Chan(rx))
                    .unwrap(),
            };
        }
    }
    match handle_hints_with_key_and_mode(
        st,
        &method,
        &path,
        &query,
        &body,
        session,
        turn_kind,
        ephemeral,
        hints,
        api_key_hash,
        mode_hdr,
    )
    .await
    {
        Reply::Json(code, v) => json_resp(code, &v),
        Reply::Stream(rx) => Response::builder()
            .status(200)
            .header("Content-Type", "text/event-stream")
            .header("Cache-Control", "no-cache")
            .body(RBody::Chan(rx))
            .unwrap(),
    }
}

/// Handle OpenAI `response_format: { "type": "json_schema", "json_schema": { "schema": ... } }`
/// requests using the exact deterministic JSON Schema fast-forward engine (`crate::json_ff`),
/// while leaving all other requests (`text`, `json_object`, `grammar`, etc.) on the standard
/// `service` path untouched.
async fn try_handle_json_schema_request<E: Engine>(
    st: Arc<State<E>>,
    path: &str,
    body: &[u8],
    session: Option<String>,
    ephemeral: bool,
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

    let is_chat = path == "/v1/chat/completions";
    if is_chat {
        if let Err(j) = crate::api::check_n(&b) {
            return Some(Reply::Json(400, j));
        }
    }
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
    if let Some(ff) = b.get("json_ff").and_then(serde_json::Value::as_bool) {
        gp.json_ff = ff;
    }
    gp.ephemeral = ephemeral;
    gp.session = session;

    let (prompt, prompt_text) = if is_chat {
        let rendered = if let Some(ref tmpl) = st.tmpl {
            let inputs = match chat::chat_inputs(&b, &st.cfg.chat_opts, tmpl) {
                Ok(i) => i,
                Err(e) => {
                    return Some(Reply::Json(
                        400,
                        crate::api::error_json(400, &e.to_string()),
                    ))
                }
            };
            match chat::apply(tmpl, &inputs) {
                Ok(app) => app.prompt,
                Err(e) => {
                    return Some(Reply::Json(
                        400,
                        crate::api::error_json(400, &format!("{e:#}")),
                    ))
                }
            }
        } else {
            let mut joined = String::new();
            if let Some(msgs) = b.get("messages").and_then(serde_json::Value::as_array) {
                for m in msgs {
                    if let Some(c) = m.get("content").and_then(serde_json::Value::as_str) {
                        joined.push_str(c);
                        joined.push('\n');
                    }
                }
            }
            joined
        };
        let toks = st.tok.encode(&rendered, false, true);
        (toks, rendered)
    } else {
        let pstr = b
            .get("prompt")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string();
        let toks = st.tok.encode(&pstr, true, true);
        (toks, pstr)
    };

    if prompt.is_empty() {
        return Some(Reply::Json(
            400,
            crate::api::error_json(400, "empty prompt"),
        ));
    }
    if prompt.len() >= st.n_ctx {
        return Some(Reply::Json(
            400,
            crate::api::exceed_context_json(prompt.len(), st.n_ctx),
        ));
    }

    let stream = b
        .get("stream")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let model = st.cfg.model_name.clone();
    let fingerprint = st.cfg.fingerprint.clone();

    if !stream {
        let st2 = st.clone();
        let gp2 = gp.clone();
        let res = tokio::task::spawn_blocking(move || {
            let mut w = st2.worker.lock().unwrap();
            w.generate(&st2.tok, &prompt, &gp2, &mut |_| true)
        })
        .await;
        return Some(match res {
            Ok(Ok(r)) => {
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
                    let mut resp =
                        crate::api::chat_response(&meta, &msg, &r, gp.n_probs > 0, false);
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
                        false,
                        false,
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
            Ok(Err(crate::generate::GenError::ExceedContext(np, nc))) => {
                Reply::Json(400, crate::api::exceed_context_json(np, nc))
            }
            Ok(Err(e)) => Reply::Json(500, crate::api::error_json(500, &format!("{e:?}"))),
            Err(e) => Reply::Json(500, crate::api::error_json(500, &e.to_string())),
        });
    }

    let (tx, rx) = mpsc::channel::<String>(256);
    let meta = crate::api::ChatMeta {
        id: format!("chatcmpl-{}", crate::api::random_hex()),
        model: model.clone(),
        created: crate::api::now_secs(),
        fingerprint,
    };
    let fast_sse = crate::api::ChatChunkFast::new(&meta);
    let n_prompt = prompt.len();
    tokio::spawn(async move {
        if is_chat {
            let _ = tx.send(fast_sse.sse_role_chunk()).await;
        }
        let tx2 = tx.clone();
        let st2 = st.clone();
        let gp2 = gp.clone();
        let fast_sse2 = crate::api::ChatChunkFast::new(&meta);
        let res = tokio::task::spawn_blocking(move || {
            let mut w = st2.worker.lock().unwrap();
            w.generate(&st2.tok, &prompt, &gp2, &mut |part| {
                if part.text.is_empty() {
                    return true;
                }
                let frame = if is_chat {
                    fast_sse2.sse_text_delta("", &part.text)
                } else {
                    let j = crate::api::completion_partial(
                        &part.text,
                        part.n_decoded,
                        n_prompt,
                        &part.probs,
                        false,
                    );
                    format!("data: {}\n\n", serde_json::to_string(&j).unwrap())
                };
                tx2.blocking_send(frame).is_ok()
            })
        })
        .await;
        if let Ok(Ok(r)) = res {
            if is_chat {
                let fin = crate::api::chat_chunk(
                    &meta,
                    serde_json::json!({}),
                    Some(crate::api::finish_reason(r.stop, false)),
                );
                let _ = tx
                    .send(format!(
                        "data: {}\n\ndata: [DONE]\n\n",
                        serde_json::to_string(&fin).unwrap()
                    ))
                    .await;
            } else {
                let fin =
                    crate::api::completion_final(&model, &prompt_text, &r, true, &gp, false, false);
                let _ = tx
                    .send(format!(
                        "data: {}\n\n",
                        serde_json::to_string(&fin).unwrap()
                    ))
                    .await;
            }
        }
    });
    Some(Reply::Stream(rx))
}
