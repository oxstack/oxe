//! Cluster discovery, placement and HTTP/1 routing over supervised oxe nodes.
use crate::serve_cmd::ClientAccess;
use bytes::Bytes;
use http_body_util::{combinators::UnsyncBoxBody, BodyExt, Full, Limited, StreamBody};
use hyper::{
    body::Incoming, header, service::service_fn, Method, Request, Response, StatusCode, Uri,
};
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    convert::Infallible,
    fs,
    io::Read,
    net::SocketAddr,
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex, Weak,
    },
    time::{Duration, Instant},
};
use tokio::{
    net::{TcpListener, TcpStream},
    time::timeout,
};

#[path = "cluster_iroh.rs"]
mod mesh;
#[path = "shared.rs"]
mod shared;
use crate::fleet::Prefix;
const HELP: &str = "oxe cluster id [--iroh-key PATH]
Use oxe://ID (Helsinki) or iroh://ID with [--iroh-key PATH] [--relay ox|public | --relay-url HTTPS_URL].
serve and join accept --iroh [--allow-peer ID].
oxe cluster probe|status [--json]
oxe cluster status [--master URL] [--master-host HOST] [--api-key-file PATH] [--json]
oxe cluster plan MODEL [--master URL] [--master-host HOST] [--api-key-file PATH] [--json]
oxe cluster join --master URL [--name NAME] (--advertise URL | --iroh) [--local URL] [--join-key-file PATH]
  [--host HOST] [--master-host HOST] [--worker-key-file PATH] [--role worker] [--tags a,b]
  [--priority N] [--throughput N] [--lease-secs 30] [--heartbeat-secs 10] [--drain-timeout-secs 30]
oxe cluster serve [--listen 127.0.0.1:8095] [--allow-remote] [--api-key-file PATH]
  [--join-key-file PATH] [--local URL] [--worker-key-file PATH] [--shared-prefill auto|off]
Static commands accept --config PATH (default ~/.config/oxe/cluster.toml) and --nodes URL[=HOST],...
For tunnels use --nodes http://127.0.0.1:18090=127.0.0.1:8090
See docs/CLUSTER.md for node credentials and model sizing.";

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    allowed_peers: Vec<String>,
    fallbacks: BTreeMap<String, Fallback>,
    nodes: BTreeMap<String, NodeConfig>,
    models: BTreeMap<String, Size>,
}
#[derive(Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct NodeConfig {
    url: String,
    host: Option<String>,
    api_key: Option<String>,
    #[serde(skip_serializing)]
    api_key_file: Option<PathBuf>,
    priority: i32,
    role: Option<String>,
    tags: Vec<String>,
    throughput: Option<u32>,
}
#[derive(Clone, Copy, Default, Deserialize, Serialize)]
struct Size {
    #[serde(alias = "memory_bytes")]
    required_bytes: u64,
    #[serde(default)]
    layers: u32,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Fallback {
    One(String),
    Many(Vec<String>),
}
impl Fallback {
    fn models(&self) -> &[String] {
        match self {
            Self::One(m) => std::slice::from_ref(m),
            Self::Many(v) => v,
        }
    }
}
struct Node {
    name: String,
    cfg: NodeConfig,
    uri: Uri,
    peer: Option<iroh::EndpointId>,
    host: header::HeaderValue,
    auth: Option<header::HeaderValue>,
    pending: AtomicUsize,
    link_sample: Mutex<Option<(Instant, f64)>>,
}

fn worker_host(uri: &Uri, configured: Option<&str>) -> Result<header::HeaderValue, &'static str> {
    const INVALID: &str = "invalid node host (expected host[:port])";
    let raw = configured
        .or_else(|| uri.authority().map(|a| a.as_str()))
        .ok_or(INVALID)?;
    let authority = raw
        .parse::<hyper::http::uri::Authority>()
        .map_err(|_| INVALID)?;
    // HTTP authorities can include userinfo, but Host must not.
    if raw.contains('@') {
        return Err(INVALID);
    }
    let name = authority.host();
    let valid_name = if let Some(ip) = name.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        ip.parse::<std::net::Ipv6Addr>().is_ok()
    } else {
        !name.is_empty()
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    };
    if !valid_name {
        return Err(INVALID);
    }
    if raw != name {
        let port = raw
            .strip_prefix(name)
            .and_then(|s| s.strip_prefix(':'))
            .ok_or(INVALID)?;
        if !port.bytes().all(|b| b.is_ascii_digit()) || authority.port_u16().unwrap_or(0) == 0 {
            return Err(INVALID);
        }
    }
    header::HeaderValue::from_str(raw).map_err(|_| INVALID)
}

fn valid_key(key: &str) -> bool {
    !key.is_empty() && key.bytes().all(|b| b.is_ascii_graphic())
}
fn valid_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}
impl Node {
    fn branded(&self) -> bool {
        self.uri.scheme_str() == Some("oxe")
    }

    fn master(c: NodeConfig) -> Result<Self, String> {
        Self::origin("master".into(), c, None)
    }
    fn new(name: String, c: NodeConfig) -> Result<Self, String> {
        Self::origin(name, c, Some("127.0.0.1:8090"))
    }
    fn origin(name: String, mut c: NodeConfig, mesh_host: Option<&str>) -> Result<Self, String> {
        if !valid_name(&name)
            || c.url.contains('#')
            || c.throughput == Some(0)
            || c.tags
                .iter()
                .chain(c.role.iter())
                .any(|v| v.chars().any(char::is_control))
        {
            return Err("invalid node settings".into());
        }
        let uri = c.url.parse::<Uri>().map_err(|_| "invalid node URL")?;
        if !matches!(uri.scheme_str(), Some("http" | "iroh" | "oxe"))
            || uri.host().is_none()
            || uri.authority().unwrap().as_str().contains('@')
            || uri.path() != "/"
            || uri.query().is_some()
        {
            return Err(
                "expected http://host[:port], oxe://ID or iroh://ID without credentials or path"
                    .into(),
            );
        }
        worker_host(&uri, None)?;
        let peer = if matches!(uri.scheme_str(), Some("iroh" | "oxe")) {
            Some(mesh::peer(uri.authority().unwrap().as_str())?)
        } else {
            None
        };
        let host = worker_host(&uri, c.host.as_deref().or(peer.and(mesh_host)))?;
        let auth = if let Some(key) = c.api_key.take() {
            if !valid_key(&key) {
                return Err("empty node key".into());
            }
            let mut h = header::HeaderValue::from_str(&format!("Bearer {}", key.trim()))
                .map_err(|_| "invalid node key")?;
            h.set_sensitive(true);
            Some(h)
        } else {
            None
        };
        Ok(Node {
            name,
            cfg: c,
            uri,
            peer,
            host,
            auth,
            pending: AtomicUsize::new(0),
            link_sample: Mutex::default(),
        })
    }
}
#[path = "cluster_join.rs"]
mod agent;
fn read_key(path: &str) -> Result<String, String> {
    read_key_file(path, false)
}

fn read_worker_key(path: &str) -> Result<String, String> {
    read_key_file(path, true)
}

fn read_key_file(path: &str, skip_comments: bool) -> Result<String, String> {
    const LIMIT: u64 = 64 << 10;
    let mut text = String::new();
    fs::File::open(path)
        .and_then(|file| file.take(LIMIT + 1).read_to_string(&mut text))
        .map_err(|e| format!("key file: {e}"))?;
    if text.len() as u64 > LIMIT {
        return Err("oversized key file".into());
    }
    text.lines()
        .map(str::trim)
        .find(|k| !k.is_empty() && !(skip_comments && k.starts_with('#')))
        .filter(|k| valid_key(k))
        .map(String::from)
        .ok_or("invalid key file".into())
}
fn runtime() -> Result<tokio::runtime::Runtime, String> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| e.to_string())
}
pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args.iter().any(|a| matches!(a.as_str(), "--help" | "-h")) {
        println!("{HELP}");
        return Ok(());
    }
    let cmd = args[0].as_str();
    let (opts, rest) = mesh::parse(&args[1..])?;
    if (opts.listen && !matches!(cmd, "join" | "serve"))
        || (!opts.allowed.is_empty() && !opts.listen)
    {
        return Err(HELP.into());
    }
    if cmd == "id" && rest.is_empty() {
        println!("{}", opts.origin(opts.secret()?.public()));
        return Ok(());
    }
    let mut join_file = std::env::var("OXE_CLUSTER_JOIN_KEY_FILE")
        .ok()
        .filter(|s| !s.is_empty());
    if cmd == "join" {
        return runtime()?.block_on(agent::run(&rest, join_file, opts));
    }
    let mut master = None;
    let mut master_host = None;
    let mut local = None;
    let mut args = rest.iter();
    let model = match cmd {
        "plan" => Some(
            args.next()
                .filter(|m| !m.starts_with('-'))
                .ok_or("plan requires a model")?,
        ),
        "probe" | "serve" | "status" => None,
        _ => return Err(HELP.into()),
    };
    let mut config = None;
    let mut urls = Vec::new();
    let mut json = false;
    let mut address: SocketAddr = "127.0.0.1:8095".parse().unwrap();
    let mut key_file = None;
    let mut worker_key_file = None;
    let mut shared = true;
    let mut remote = false;
    while let Some(a) = args.next() {
        let mut value = || {
            args.next()
                .filter(|s| !s.starts_with("--"))
                .ok_or_else(|| format!("missing value for {a}"))
        };
        match a.as_str() {
            "--shared-prefill" if cmd == "serve" => {
                shared = match value()?.as_str() {
                    "auto" => true,
                    "off" => false,
                    _ => return Err("expected --shared-prefill auto|off".into()),
                }
            }
            "--json" if cmd != "serve" => json = true,
            "--config" => config = Some(PathBuf::from(value()?)),
            "--nodes" => urls.extend(value()?.split(',')),
            "--listen" if cmd == "serve" => {
                address = value()?.parse().map_err(|_| "invalid listen address")?
            }
            "--local" if cmd == "serve" => local = Some(value()?.clone()),
            "--worker-key-file" if cmd == "serve" => worker_key_file = Some(value()?.clone()),
            "--join-key-file" if cmd == "serve" => join_file = Some(value()?.clone()),
            "--master" if matches!(cmd, "status" | "plan") => master = Some(value()?.clone()),
            "--master-host" if matches!(cmd, "status" | "plan") => {
                master_host = Some(value()?.clone())
            }
            "--api-key-file" if cmd != "probe" => key_file = Some(value()?.clone()),
            "--allow-remote" if cmd == "serve" => remote = true,
            _ => return Err(HELP.into()),
        }
    }
    if let Some(url) = master {
        let node = Node::master(NodeConfig {
            url,
            host: master_host,
            api_key: key_file.as_deref().map(read_key).transpose()?,
            ..Default::default()
        })?;
        let (mut result, _) = runtime()?
            .block_on(async {
                if node.peer.is_some() {
                    mesh::mesh(node.branded()).await?;
                }
                Ok::<_, String>(get(&node, "/_cluster/status").await)
            })?
            .filter(|(v, _)| v["nodes"].is_array())
            .ok_or("master status unavailable, check address and client key")?;
        let reports: Vec<Report> =
            serde_json::from_value(result["nodes"].clone()).map_err(|_| "invalid master status")?;
        if let Some(m) = model {
            let size = result["model_sizes"]
                .get(m)
                .and_then(|v| serde_json::from_value(v.clone()).ok());
            result["plan"] = plan(&reports, m, size);
        }
        if json {
            println!("{}", serde_json::to_string_pretty(&result).unwrap())
        } else {
            display(&reports, &result)
        }
        return Ok(());
    }
    let implicit = config.is_none();
    let path = config.or_else(|| {
        (urls.is_empty() && local.is_none()).then(|| {
            std::env::var_os("XDG_CONFIG_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".config")
                })
                .join("oxe/cluster.toml")
        })
    });
    let mut cfg = Config::default();
    if let Some(path) = path.filter(|p| !implicit || !opts.listen || p.exists()) {
        // Parser errors may contain lines with inline credentials.
        cfg = toml_edit::de::from_str(
            &fs::read_to_string(&path).map_err(|e| format!("cluster config: {e}"))?,
        )
        .map_err(|_| "invalid cluster TOML (see docs/CLUSTER.md)")?;
        for c in cfg.nodes.values_mut() {
            if let Some(file) = c.api_key_file.take() {
                if c.api_key.is_some() {
                    return Err("choose api_key or api_key_file".into());
                }
                let keys = fs::read_to_string(path.with_file_name(file))
                    .map_err(|e| format!("node key file: {e}"))?;
                c.api_key = Some(
                    keys.lines()
                        .map(str::trim)
                        .find(|s| !s.is_empty())
                        .ok_or("empty node key file")?
                        .into(),
                );
            }
        }
    }
    for (i, entry) in urls.into_iter().enumerate() {
        let (url, host) = match entry.split_once('=') {
            Some((url, host)) => (url.trim(), Some(host.to_owned())),
            None => (entry.trim(), None),
        };
        if cfg
            .nodes
            .insert(
                format!("node-{}", i + 1),
                NodeConfig {
                    url: url.into(),
                    host,
                    ..Default::default()
                },
            )
            .is_some()
        {
            return Err("duplicate node name".into());
        }
    }
    let worker_key = worker_key_file
        .as_deref()
        .map(|path| {
            let uri = local.as_deref().and_then(|url| url.parse::<Uri>().ok());
            if !uri.as_ref().and_then(Uri::host).is_some_and(|host| {
                host == "localhost"
                    || host
                        .trim_matches(['[', ']'])
                        .parse::<std::net::IpAddr>()
                        .is_ok_and(|ip| ip.is_loopback())
            }) {
                return Err("--worker-key-file requires a loopback --local URL".into());
            }
            read_worker_key(path)
        })
        .transpose()?;
    if let Some(url) = local {
        if cfg
            .nodes
            .insert(
                "master".into(),
                NodeConfig {
                    url,
                    role: Some("master".into()),
                    api_key: worker_key,
                    ..Default::default()
                },
            )
            .is_some()
        {
            return Err("duplicate master".into());
        }
    }
    for (from, f) in &cfg.fallbacks {
        if f.models().is_empty()
            || std::iter::once(from)
                .chain(f.models())
                .any(|v| !valid_key(v) || v.len() > 512)
        {
            return Err("invalid fallback model".into());
        }
    }
    if cfg.nodes.len() > 32 || (cfg.nodes.is_empty() && !(opts.listen && join_file.is_some())) {
        return Err("configure 1 to 32 nodes".into());
    }
    let mut nodes = Vec::new();
    for (name, c) in cfg.nodes {
        nodes.push(Node::new(name, c)?);
    }
    runtime()?.block_on(async {
        if nodes.iter().any(|n| n.peer.is_some()) {
            mesh::mesh(nodes.iter().any(Node::branded)).await?;
        }
        if cmd == "serve" {
            let keys = oxe_supervisor::client_auth::load_keys(key_file, "oxe cluster serve")?;
            if !address.ip().is_loopback() && (!remote || keys.is_empty()) {
                return Err("non-loopback requires --allow-remote and --api-key-file".into());
            }
            let join = join_file.as_deref().map(read_key).transpose()?;
            if join.as_ref().is_some_and(|j| {
                keys.iter()
                    .any(|k| oxe_supervisor::client_auth::ct_eq(j.as_bytes(), k))
            }) {
                return Err("use separate join and inference keys".into());
            }
            let listen = if opts.listen {
                let mut allowed = opts.allowed.clone();
                for p in cfg.allowed_peers {
                    allowed.push(mesh::peer(&p)?);
                }
                if allowed.is_empty() && keys.is_empty() {
                    return Err(
                        "--iroh requires --api-key-file or --allow-peer to protect inference"
                            .into(),
                    );
                }
                Some((mesh::mesh(false).await?, allowed))
            } else {
                None
            };
            return serve(
                address,
                keys,
                nodes,
                join,
                cfg.fallbacks,
                cfg.models,
                (listen, shared),
            )
            .await
            .map_err(|e| e.to_string());
        }
        let reports = discover(&nodes).await;
        let mut result = summary(&reports);
        if let Some(m) = model {
            result["plan"] = plan(&reports, m, cfg.models.get(m).copied());
        }
        if json {
            println!("{}", serde_json::to_string_pretty(&result).unwrap())
        } else {
            display(&reports, &result)
        }
        Ok(())
    })
}

// One connection per request. Dropping a pending request or response stream
// closes the socket even if the peer is still computing its first token.
struct Driver(tokio::task::JoinHandle<Result<(), hyper::Error>>);
impl Drop for Driver {
    fn drop(&mut self) {
        self.0.abort()
    }
}
enum Failure {
    Connect,
    Submitted,
}

async fn send(
    node: &Node,
    req: Request<Full<Bytes>>,
) -> Result<(Response<Incoming>, Driver), Failure> {
    if let Some(id) = node.peer {
        let stream = mesh::open(id, node.branded()).await?;
        return exchange(node, req, stream)
            .await
            .inspect_err(|_| mesh::forget(id));
    }
    let host = node
        .uri
        .host()
        .ok_or(Failure::Connect)?
        .trim_matches(['[', ']']);
    let stream = timeout(
        Duration::from_secs(2),
        TcpStream::connect((host, node.uri.port_u16().unwrap_or(80))),
    )
    .await
    .map_err(|_| Failure::Connect)?
    .map_err(|_| Failure::Connect)?;
    stream.set_nodelay(true).map_err(|_| Failure::Connect)?;
    exchange(node, req, stream).await
}
async fn exchange<T: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static>(
    node: &Node,
    mut req: Request<Full<Bytes>>,
    stream: T,
) -> Result<(Response<Incoming>, Driver), Failure> {
    req.headers_mut().insert(header::HOST, node.host.clone());
    if let Some(auth) = &node.auth {
        req.headers_mut()
            .insert(header::AUTHORIZATION, auth.clone());
    }
    let (mut tx, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .map_err(|_| Failure::Connect)?;
    let driver = Driver(tokio::spawn(conn));
    Ok((
        tx.send_request(req).await.map_err(|_| Failure::Submitted)?,
        driver,
    ))
}

async fn get(node: &Node, path: &str) -> Option<(Value, u64)> {
    let start = Instant::now();
    timeout(
        Duration::from_secs(if node.peer.is_some() { 6 } else { 2 }),
        async {
            let (r, _driver) = send(node, Request::get(path).body(Full::default()).ok()?)
                .await
                .ok()?;
            if !r.status().is_success() {
                return Some((Value::Null, start.elapsed().as_micros() as u64));
            }
            let limit = if path == "/_cluster/status" {
                8 * 1024 * 1024
            } else {
                256 * 1024
            };
            let b = Limited::new(r.into_body(), limit)
                .collect()
                .await
                .ok()?
                .to_bytes();
            let v: Value = serde_json::from_slice(&b).ok()?;
            Some((v, start.elapsed().as_micros() as u64))
        },
    )
    .await
    .ok()
    .flatten()
}

const MODEL_LIMITS: [&str; 3] = ["context_window", "context_length", "max_output"];

#[derive(Clone, Deserialize, Serialize, Default)]
struct Report {
    #[serde(default)]
    prefix: Option<Prefix>,
    #[serde(default)]
    cache_epoch: Option<u64>,
    #[serde(default)]
    mesh_gguf: Option<crate::fleet::Capability>,
    #[serde(default)]
    link_mbps: Option<f64>,
    #[serde(default)]
    mesh_decoding: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    iroh_origin: Option<String>,
    origin: String,
    state: String,
    lease_ttl_secs: Option<u64>,
    lease_remaining_secs: Option<u64>,
    last_seen_ago_secs: Option<u64>,
    in_flight: usize,
    name: String,
    healthy: bool,
    reachable: bool,
    platform: Option<String>,
    silicon: Option<String>,
    active_model: Option<String>,
    loaded_models: Vec<String>,
    models: Vec<String>,
    active_streams: u64,
    queued_requests: u64,
    max_concurrent: Option<u64>,
    available_memory_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    total_memory_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    transport: Option<String>,
    rtt_ms: Option<f64>,
    priority: i32,
    throughput: u32,
    role: Option<String>,
    tags: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    sizes: BTreeMap<String, Size>,
    #[serde(skip)]
    routes: BTreeMap<String, Value>,
    #[serde(skip)]
    limits: BTreeMap<String, BTreeMap<&'static str, u64>>,
}
fn healthy_response(h: &Value) -> bool {
    h.is_object()
        && matches!(
            h["status"].as_str(),
            None | Some("ok" | "healthy" | "ready")
        )
}
async fn probe(node: &Node) -> Report {
    let (health, props, status, catalog) = tokio::join!(
        get(node, "/health"),
        get(node, "/props"),
        get(node, "/_local/status"),
        get(node, "/v1/models")
    );
    let reachable = [&health, &props, &status, &catalog]
        .iter()
        .any(|v| v.is_some());
    let rtt_ms = health.as_ref().map(|(_, us)| *us as f64 / 1000.);
    let (h, p, s, c) = (
        health.unwrap_or_default().0,
        props.unwrap_or_default().0,
        status.unwrap_or_default().0,
        catalog.unwrap_or_default().0,
    );
    let field = |k: &str| {
        [&s, &p, &h]
            .into_iter()
            .find_map(|v| v.get(k).filter(|a| !a.is_null()))
            .unwrap_or(&Value::Null)
    };
    let string = |k| field(k).as_str().map(str::to_owned);
    let num = |k| field(k).as_u64();
    let cache_epoch = num("cache_epoch");
    let prefix = serde_json::from_value::<Prefix>(s["prefix"].clone())
        .ok()
        .filter(|p| p.live(cache_epoch));
    let mesh_gguf = serde_json::from_value::<crate::fleet::Capability>(s["mesh_gguf"].clone()).ok();
    let mut r = Report {
        mesh_decoding: s["mesh_decoding"] == true,
        cache_epoch,
        prefix,
        mesh_gguf,
        iroh_origin: node
            .peer
            .map(|id| format!("{}://{id}", node.uri.scheme_str().unwrap())),
        name: node.name.clone(),
        reachable,
        healthy: healthy_response(&h),
        platform: string("platform").or_else(|| string("os")),
        silicon: string("silicon").or_else(|| string("chip")),
        active_model: string("active_model"),
        active_streams: num("active_streams")
            .or_else(|| num("active_requests"))
            .unwrap_or(0),
        queued_requests: num("queued_requests").unwrap_or(0),
        max_concurrent: num("max_concurrent"),
        transport: node.peer.and_then(mesh::transport),
        total_memory_bytes: num("total_memory_bytes")
            .or_else(|| num("total_bytes"))
            .or_else(|| num("mem_total_bytes")),
        available_memory_bytes: num("available_memory_bytes")
            .or_else(|| num("available_bytes"))
            .or_else(|| num("mem_available_bytes")),
        rtt_ms,
        priority: node.cfg.priority,
        role: Some(node.cfg.role.clone().unwrap_or_else(|| "worker".into())),
        tags: node.cfg.tags.clone(),
        throughput: node
            .cfg
            .throughput
            .or_else(|| num("throughput").and_then(|v| v.try_into().ok()))
            .unwrap_or(1)
            .max(1),
        ..Default::default()
    };
    let id = |v: &Value| v.as_str().or_else(|| v["id"].as_str()).map(str::to_owned);
    for row in c["data"].as_array().into_iter().flatten() {
        if let Some(m) = id(row) {
            if let Ok(size) = serde_json::from_value(row.clone()) {
                r.sizes.insert(m.clone(), size);
            }
            for key in MODEL_LIMITS {
                if let Some(value) = row[key].as_u64() {
                    r.limits
                        .entry(m.clone())
                        .or_default()
                        .entry(key)
                        .and_modify(|v| *v = (*v).min(value))
                        .or_insert(value);
                }
            }
            r.record_route(m, row);
        }
    }
    r.origin = "static".into();
    r.state = if r.healthy { "online" } else { "offline" }.into();
    r.last_seen_ago_secs = r.healthy.then_some(0);
    r.models.sort();
    r.models.dedup();
    r.loaded_models = field("loaded_models")
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(id)
        .collect();
    if !matches!(field("state").as_str(), Some("hibernated" | "loading")) {
        r.loaded_models.extend(string("loaded"));
    }
    r.loaded_models.extend(r.active_model.clone());
    r.loaded_models.sort();
    r.loaded_models.dedup();
    r
}
async fn discover(nodes: &[Node]) -> Vec<Report> {
    futures_util::future::join_all(nodes.iter().map(probe)).await
}

fn summary(reports: &[Report]) -> Value {
    let healthy = reports.iter().filter(|r| r.healthy);
    let total = |f: fn(&Report) -> u64| healthy.clone().map(f).fold(0, u64::saturating_add);
    let peers = server::routing::mesh_peers(
        reports
            .iter()
            .filter(|r| r.iroh_origin.is_some() || r.lease_ttl_secs.is_some())
            .map(|r| (r.healthy, r.state.as_str())),
    );
    json!({"mesh_peers":peers,"nodes":reports,"healthy":healthy.clone().count(),"total":reports.len(),
        "active_streams":total(|r|r.active_streams),"queued_requests":total(|r|r.queued_requests),
        "available_memory_bytes":total(|r|r.available_memory_bytes.unwrap_or(0)),
        "memory_reporting_nodes":healthy.filter(|r|r.available_memory_bytes.is_some()).count()})
}
fn display(reports: &[Report], result: &Value) {
    println!(
        "{}/{} healthy, {} active, {} queued, {:.2} GiB reported available",
        result["healthy"],
        result["total"],
        result["active_streams"],
        result["queued_requests"],
        result["available_memory_bytes"].as_u64().unwrap() as f64 / 1073741824.
    );
    println!("NODE             HEALTH       PLATFORM/SILICON      ACTIVE MODEL   BUSY+QUEUE  FREE GiB   RTT ms  LOADED / CATALOG");
    for r in reports {
        println!(
            "{:<16} {:<12} {:<21} {:<14} {:>4}+{:<5} {:>9} {:>8}  {} / {}",
            r.name,
            if r.healthy {
                "ok"
            } else if r.reachable {
                "unhealthy"
            } else {
                "unreachable"
            },
            format!(
                "{}/{}",
                r.platform.as_deref().unwrap_or("-"),
                r.silicon.as_deref().unwrap_or("-")
            ),
            r.active_model.as_deref().unwrap_or("-"),
            r.active_streams,
            r.queued_requests,
            r.available_memory_bytes
                .map(|b| format!("{:.2}", b as f64 / 1073741824.))
                .unwrap_or("-".into()),
            r.rtt_ms.map(|ms| format!("{ms:.2}")).unwrap_or("-".into()),
            r.loaded_models.join(","),
            format_args!(
                "{}  {} {} lease={}s",
                r.models.join(","),
                r.origin,
                r.state,
                r.lease_remaining_secs
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "-".into())
            )
        );
    }
    if let Some(p) = result.get("plan") {
        println!(
            "{}\nPrimary: {}  Replicas: {}",
            p["diagnostic"].as_str().unwrap(),
            p["primary"].as_str().unwrap_or("-"),
            p["replicas"]
        );
        for row in p["when_awake"].as_array().into_iter().flatten() {
            println!(
                "Additional capacity when awake: {} ({})",
                row["name"], row["state"]
            );
        }
        for range in p["split"].as_array().into_iter().flatten() {
            println!(
                "{} layers [{}, {})",
                range["node"].as_str().unwrap(),
                range["start"],
                range["end"]
            );
        }
    }
}

impl Report {
    fn resident(&self, m: &str) -> bool {
        let base = m
            .rsplit_once(':')
            .filter(|(_, mode)| matches!(*mode, "strict" | "fast" | "turbo"))
            .map(|(id, _)| id);
        self.loaded_models
            .iter()
            .any(|id| id == m || Some(id.as_str()) == base)
    }
    fn hosts(&self, m: &str) -> bool {
        self.healthy && self.models.iter().any(|id| id == m)
    }
    fn busy(&self, pending: u64) -> bool {
        self.queued_requests > 0
            || self
                .max_concurrent
                .is_some_and(|limit| self.active_streams.max(pending) >= limit)
    }
    fn rank(&self, m: &str, pending: u64, sticky: bool) -> impl Ord {
        use std::cmp::Reverse;
        let load = self.active_streams.max(pending);
        let busy = self.busy(pending);
        (
            busy,
            !sticky || busy,
            !self.resident(m),
            self.queued_requests,
            load,
            Reverse(self.priority),
            self.rtt_ms.unwrap_or_default().round() as u64,
            Reverse(self.throughput),
            Reverse(self.available_memory_bytes),
        )
    }
}

// Highest averages apportionment with a hard per-node capacity. Cross products
// fit in u128 (64-bit bytes, 32-bit throughput, <= 16384 layers).
fn split(nodes: &[&Report], size: Size) -> Option<Vec<Value>> {
    if !(1..=16384).contains(&size.layers) || size.required_bytes == 0 {
        return None;
    }
    let bytes = size.required_bytes.div_ceil(size.layers.into());
    let mut counts = vec![0u32; nodes.len()];
    for _ in 0..size.layers {
        let weight = |i: usize| {
            u128::from(nodes[i].available_memory_bytes.unwrap_or(0))
                * u128::from(nodes[i].throughput)
        };
        let winner = (0..nodes.len())
            .filter(|&i| {
                u64::from(counts[i]) < nodes[i].available_memory_bytes.unwrap_or(0) / bytes
            })
            .max_by(|&a, &b| {
                (weight(a) * u128::from(counts[b] + 1))
                    .cmp(&(weight(b) * u128::from(counts[a] + 1)))
            })?;
        counts[winner] += 1;
    }
    let mut start = 0;
    Some(
        nodes
            .iter()
            .zip(counts)
            .filter(|(_, n)| *n > 0)
            .map(|(r, n)| {
                let row =
                    json!({"node":r.name,"start":start,"end":start+n,"bytes":bytes*u64::from(n)});
                start += n;
                row
            })
            .collect(),
    )
}
fn plan(reports: &[Report], m: &str, size: Option<Size>) -> Value {
    let healthy: Vec<_> = reports.iter().filter(|r| r.healthy).collect();
    let size = size
        .or_else(|| {
            healthy
                .iter()
                .filter_map(|r| r.sizes.get(m))
                .max_by_key(|s| s.required_bytes)
                .copied()
        })
        .unwrap_or_default();
    let fits = |r: &Report| {
        size.required_bytes == 0
            || r.available_memory_bytes
                .is_none_or(|b| b >= size.required_bytes)
    };
    let mut hosts: Vec<_> = healthy
        .iter()
        .copied()
        .filter(|r| r.hosts(m) && (r.resident(m) || fits(r)))
        .collect();
    let elastic = reports
        .iter()
        .any(|r| r.origin == "dynamic" || r.role.as_deref() == Some("master"));
    hosts.sort_by_key(|r| {
        (
            elastic && r.busy(r.in_flight as u64),
            std::cmp::Reverse(if elastic { r.priority } else { 0 }),
            !r.resident(m),
            r.available_memory_bytes.is_none(),
            r.rank(m, r.in_flight as u64, false),
        )
    });
    let mut ranges = None;
    let diagnostic = if !hosts.is_empty() {
        if size.required_bytes == 0 || hosts[0].available_memory_bytes.is_none() {
            "Catalog placement; memory fit unknown."
        } else {
            "Resident or sufficient reported memory."
        }
    } else if healthy.is_empty() {
        "No healthy nodes."
    } else if healthy.iter().all(|r| !fits(r)) {
        ranges = split(&healthy, size);
        if ranges.is_some() {
            "Exceeds single-node memory. Phase 2 pipeline-parallel sharding required (proposal only)."
        } else if !(1..=16384).contains(&size.layers) {
            "Exceeds single-node memory. Phase 2 requires a layer count (1..16384)."
        } else {
            "Exceeds single-node memory. Insufficient aggregate layer capacity for Phase 2."
        }
    } else {
        "No healthy catalog host with sufficient memory. Check model registration and sizing."
    };
    json!({"model":m,"primary":hosts.first().map(|r|&r.name),"replicas":hosts.iter().skip(1).map(|r|&r.name).collect::<Vec<_>>(),
       "when_awake":reports.iter().filter(|r|!r.healthy && (r.models.is_empty()||r.models.iter().any(|id|id==m))).map(|r|json!({"name":r.name,"state":r.state})).collect::<Vec<_>>(),
       "diagnostic":diagnostic,"size":size,"split":ranges})
}

type Body = UnsyncBoxBody<Bytes, hyper::Error>;
type Key = [u8; 32];
const INFERENCE_LIMIT: usize = 32;
const CONNECTION_LIMIT: usize = INFERENCE_LIMIT + 16;

struct Router {
    shared: shared::Policy,
    iroh_origin: Option<String>,
    inference: Arc<tokio::sync::Semaphore>,
    fleet: Mutex<BTreeMap<String, Entry>>,
    join: Option<String>,
    fallbacks: BTreeMap<String, Fallback>,
    model_sizes: BTreeMap<String, Size>,
    affinity: Mutex<HashMap<Key, Weak<Node>>>,
    access: ClientAccess,
}
fn reply(status: StatusCode, value: Value) -> Response<Body> {
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(
            Full::new(Bytes::from(value.to_string()))
                .map_err(|e| match e {})
                .boxed_unsync(),
        )
        .unwrap()
}
impl Report {
    fn record_route(&mut self, id: String, row: &Value) {
        let mut metadata = json!({});
        for field in ["kind", "mode", "base_id"] {
            if let Some(value) = row.get(field) {
                if !value.is_string() {
                    metadata = Value::Null;
                    break;
                }
                metadata[field] = value.clone();
            }
        }
        self.routes
            .entry(id.clone())
            .and_modify(|current| {
                if *current != metadata {
                    *current = Value::Null;
                }
            })
            .or_insert(metadata);
        self.models.push(id);
    }
}

fn catalog(reports: &[Report]) -> Value {
    let mut models = BTreeMap::<_, Vec<_>>::new();
    for r in reports.iter().filter(|r| r.healthy) {
        for m in &r.models {
            models.entry(m).or_default().push(r);
        }
    }
    let data = models
        .into_iter()
        .filter_map(|(id, replicas)| {
            let route = replicas.first()?.routes.get(id);
            if replicas.iter().any(|r| r.routes.get(id) != route) {
                return None;
            }
            let nodes: Vec<_> = replicas.iter().map(|r| &r.name).collect();
            let mut row =
                json!({"id":id,"object":"model","owned_by":"oxe","created":0,"nodes":nodes});
            if let Some(metadata) = route {
                for (field, value) in metadata.as_object()? {
                    row[field] = value.clone();
                }
            }
            for key in MODEL_LIMITS {
                if let Some(limit) = replicas
                    .iter()
                    .filter_map(|r| r.limits.get(id)?.get(key))
                    .min()
                {
                    row[key] = json!(limit);
                }
            }
            Some(row)
        })
        .collect::<Vec<_>>();
    json!({"object":"list","data":data})
}

// Borrow prompt fields so a large array of token IDs never becomes a JSON DOM.
#[derive(Deserialize)]
struct Input<'a> {
    model: String,
    #[serde(borrow)]
    messages: Option<&'a serde_json::value::RawValue>,
    #[serde(borrow)]
    prompt: Option<&'a serde_json::value::RawValue>,
    #[serde(borrow)]
    input: Option<&'a serde_json::value::RawValue>,
}
impl Input<'_> {
    fn key(&self, headers: &hyper::HeaderMap) -> Option<Key> {
        let mut hash = Sha256::new();
        hash.update((self.model.len() as u64).to_le_bytes());
        hash.update(&self.model);
        if let Some(mode) = headers.get("x-oxe-mode") {
            hash.update((mode.len() as u64).to_le_bytes());
            hash.update(mode);
        }
        if let Some(s) = headers.get("x-oxe-session").filter(|s| !s.is_empty()) {
            hash.update(b"session");
            hash.update(s);
        } else {
            let raw = self.messages.or(self.prompt).or(self.input)?.get();
            let prefix = if let Some(array) = raw.strip_prefix('[') {
                serde_json::Deserializer::from_str(array)
                    .into_iter::<&serde_json::value::RawValue>()
                    .next()?
                    .ok()?
                    .get()
            } else {
                raw
            };
            hash.update(b"prefix");
            hash.update(&prefix.as_bytes()[..prefix.len().min(512)]);
        }
        Some(hash.finalize().into())
    }
}
struct Pending(Arc<Node>);
impl Drop for Pending {
    fn drop(&mut self) {
        self.0.pending.fetch_sub(1, Ordering::Relaxed);
    }
}
struct Entry {
    node: Arc<Node>,
    report: Report,
    ttl: Option<u64>,
    seen: Option<Instant>,
    draining: bool,
}
impl Entry {
    fn new(node: Node, ttl: Option<u64>) -> Self {
        let report = Report {
            name: node.name.clone(),
            ..Default::default()
        };
        Self {
            node: Arc::new(node),
            ttl,
            seen: ttl.map(|_| Instant::now()),
            draining: false,
            report,
        }
    }
    fn remaining(&self) -> Option<u64> {
        Some(self.ttl?.saturating_sub(self.seen?.elapsed().as_secs()))
    }
    fn state(&self) -> &'static str {
        if self.remaining() == Some(0) {
            "expired"
        } else if self.draining {
            "draining"
        } else if self.report.healthy {
            "online"
        } else {
            "offline"
        }
    }
    fn pending(&self) -> usize {
        self.node.pending.load(Ordering::Relaxed)
    }
    fn hosts(&self, m: &str) -> bool {
        self.state() == "online" && self.report.hosts(m)
    }
    fn status(&self) -> Report {
        let mut r = self.report.clone();
        r.state = self.state().into();
        r.healthy = r.state == "online";
        r.in_flight = self.pending();
        r.prefix = r.prefix.filter(|p| r.healthy && p.live(r.cache_epoch));
        r.origin = if self.ttl.is_some() {
            "dynamic"
        } else {
            "static"
        }
        .into();
        r.lease_ttl_secs = self.ttl;
        r.lease_remaining_secs = self.remaining();
        r.last_seen_ago_secs = self.seen.map(|t| t.elapsed().as_secs());
        r
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Membership {
    name: String,
    lease_ttl_secs: Option<u64>,
}
#[derive(Deserialize, Serialize)]
struct Registration {
    name: String,
    lease_ttl_secs: Option<u64>,
    #[serde(flatten)]
    cfg: NodeConfig,
}
const CONTROL_LIMIT: usize = 16 * 1024;
impl Router {
    fn snapshot(&self) -> Vec<Report> {
        self.fleet
            .lock()
            .unwrap()
            .values()
            .map(Entry::status)
            .collect()
    }
    async fn refresh(&self) {
        let nodes: Vec<_> = self
            .fleet
            .lock()
            .unwrap()
            .values()
            .filter(|e| !e.draining && e.remaining() != Some(0))
            .map(|e| e.node.clone())
            .collect();
        futures_util::future::join_all(nodes.into_iter().map(|node| async move {
            let mut report = probe(&node).await;
            self.measure(&node, &mut report).await;
            let mut fleet = self.fleet.lock().unwrap();
            if let Some(e) = fleet
                .get_mut(&node.name)
                .filter(|e| Arc::ptr_eq(&node, &e.node))
            {
                if !report.healthy && report.models.is_empty() {
                    report.models = std::mem::take(&mut e.report.models);
                }
                if report.healthy && e.ttl.is_none() {
                    e.seen = Some(Instant::now());
                }
                e.report = report;
            }
        }))
        .await;
    }
    fn candidates(&self, m: &str, key: Option<Key>, prefix: Option<&Prefix>) -> Vec<Arc<Node>> {
        let pin = key.and_then(|k| self.affinity.lock().unwrap().get(&k)?.upgrade());
        let fleet = self.fleet.lock().unwrap();
        let elastic = fleet
            .values()
            .any(|e| e.ttl.is_some() || e.node.cfg.role.as_deref() == Some("master"));
        let mut entries: Vec<_> = fleet.values().filter(|e| e.hosts(m)).collect();
        entries.sort_by_cached_key(|e| {
            let pending = e.pending() as u64;
            let r = &e.report;
            let hit = r
                .prefix
                .as_ref()
                .filter(|p| p.live(r.cache_epoch) && r.resident(m))
                .zip(prefix)
                .map_or(0, |(p, q)| p.estimated_hit(q));
            let insufficient = !r.resident(m)
                && self
                    .model_sizes
                    .get(m)
                    .or_else(|| r.sizes.get(m))
                    .zip(r.available_memory_bytes)
                    .is_some_and(|(size, free)| size.required_bytes > free);
            let speed = r
                .mesh_gguf
                .as_ref()
                .filter(|c| c.model == m)
                .map_or(r.throughput, |c| c.prefill_tps as u32);
            (
                r.busy(pending),
                insufficient,
                std::cmp::Reverse(hit),
                std::cmp::Reverse(if hit > 0 { speed } else { 0 }),
                std::cmp::Reverse(if elastic { r.priority } else { 0 }),
                r.rank(
                    m,
                    pending,
                    pin.as_ref().is_some_and(|p| Arc::ptr_eq(p, &e.node)),
                ),
            )
        });
        entries.into_iter().map(|e| e.node.clone()).collect()
    }
    // Serialize admission with drain, including retries after a failed connection.
    fn reserve(&self, node: &Arc<Node>, model: &str) -> Option<Pending> {
        let fleet = self.fleet.lock().unwrap();
        let e = fleet.get(&node.name)?;
        if !Arc::ptr_eq(node, &e.node) || !e.hosts(model) {
            return None;
        }
        node.pending.fetch_add(1, Ordering::Relaxed);
        Some(Pending(node.clone()))
    }
    async fn control(&self, req: Request<Incoming>) -> Response<Body> {
        let fail = |code: StatusCode| reply(code, json!({"error":code.canonical_reason()}));
        let Some(secret) = &self.join else {
            return fail(StatusCode::NOT_FOUND);
        };
        let headers = req.headers();
        let host = headers.get(header::HOST).and_then(|v| v.to_str().ok());
        if headers.get_all(header::HOST).iter().count() != 1
            || host.is_none_or(|v| worker_host(req.uri(), Some(v)).is_err())
            || self.access.loopback_port.is_some_and(|port| {
                oxe_supervisor::client_auth::check_host(
                    host.into_iter().map(str::as_bytes),
                    port,
                    &[],
                )
                .is_err()
            })
        {
            return fail(StatusCode::FORBIDDEN);
        }
        let token = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.as_bytes().strip_prefix(b"Bearer "));
        if headers.get_all(header::AUTHORIZATION).iter().count() != 1
            || !token.is_some_and(|t| oxe_supervisor::client_auth::ct_eq(t, secret.as_bytes()))
        {
            return fail(StatusCode::UNAUTHORIZED);
        }
        if req.method() != Method::POST || req.uri().query().is_some() {
            return fail(StatusCode::NOT_FOUND);
        }
        let (parts, body) = req.into_parts();
        let body = match timeout(
            Duration::from_secs(5),
            Limited::new(body, CONTROL_LIMIT).collect(),
        )
        .await
        {
            Ok(Ok(b)) => b.to_bytes(),
            Ok(Err(_)) => return fail(StatusCode::PAYLOAD_TOO_LARGE),
            Err(_) => return fail(StatusCode::REQUEST_TIMEOUT),
        };
        let bad = || fail(StatusCode::BAD_REQUEST);
        if body.trim_ascii_start().first() != Some(&b'{') {
            return bad();
        }
        let op = parts.uri.path().strip_prefix("/_cluster/nodes/").unwrap();
        if op == "register" {
            let Ok(Registration {
                name,
                cfg,
                lease_ttl_secs,
            }) = serde_json::from_slice(&body)
            else {
                return bad();
            };
            let ttl = lease_ttl_secs.unwrap_or(30);
            if !(10..=300).contains(&ttl)
                || cfg.api_key_file.is_some()
                || cfg.role.as_deref() == Some("master")
            {
                return bad();
            }
            let Ok(node) = Node::new(name.clone(), cfg) else {
                return bad();
            };
            // Never hold the registry lock during network I/O. Check identity again on commit.
            let conflicts = |e: &Entry| {
                e.ttl.is_none()
                    || e.node.uri != node.uri
                    || e.node.host != node.host
                    || e.node.auth != node.auth
                    || e.draining && e.remaining() != Some(0)
            };
            let previous = {
                let fleet = self.fleet.lock().unwrap();
                if fleet.get(&name).is_some_and(conflicts) {
                    return fail(StatusCode::CONFLICT);
                }
                fleet.get(&name).map(|e| e.node.clone())
            };
            let report = probe(&node).await;
            let mut fleet = self.fleet.lock().unwrap();
            // A concurrent leave or replacement invalidates an outstanding refresh.
            if previous
                .as_ref()
                .is_some_and(|old| fleet.get(&name).is_none_or(|e| !Arc::ptr_eq(&e.node, old)))
            {
                return fail(StatusCode::CONFLICT);
            }
            if let Some(e) = fleet.get_mut(&name) {
                if conflicts(e) {
                    return fail(StatusCode::CONFLICT);
                }
                if e.pending() > 0 {
                    e.ttl = Some(ttl);
                    e.seen = Some(Instant::now());
                    e.draining = false;
                    e.report = report;
                    return reply(StatusCode::OK, json!({"state":e.state()}));
                }
            } else if fleet.len() >= 32 {
                let expired = fleet
                    .iter()
                    .find(|(_, e)| e.remaining() == Some(0) && e.pending() == 0)
                    .map(|(n, _)| n.clone());
                let Some(old) = expired else {
                    return fail(StatusCode::CONFLICT);
                };
                fleet.remove(&old);
            }
            let mut entry = Entry::new(node, Some(ttl));
            entry.report = report;
            let state = entry.state();
            fleet.insert(name, entry);
            return reply(StatusCode::OK, json!({"state":state,"lease_ttl_secs":ttl}));
        }
        let Ok(Membership {
            name,
            lease_ttl_secs,
        }) = serde_json::from_slice(&body)
        else {
            return bad();
        };
        if !valid_name(&name)
            || lease_ttl_secs.is_some_and(|v| op != "heartbeat" || !(10..=300).contains(&v))
        {
            return bad();
        }
        let mut fleet = self.fleet.lock().unwrap();
        let Some(e) = fleet.get_mut(&name) else {
            return fail(StatusCode::NOT_FOUND);
        };
        if e.ttl.is_none() {
            return fail(StatusCode::CONFLICT);
        }
        match op {
            "heartbeat" => {
                if e.remaining() == Some(0) || e.draining {
                    return fail(StatusCode::NOT_FOUND);
                }
                e.ttl = lease_ttl_secs.or(e.ttl);
                e.seen = Some(Instant::now());
            }
            "drain" => {
                e.draining = true;
                e.seen = Some(Instant::now());
            }
            "leave" => {
                if let Some(id) = e.node.peer {
                    mesh::forget(id);
                }
                fleet.remove(&name);
                return reply(StatusCode::OK, json!({"state":"offline"}));
            }
            _ => return fail(StatusCode::NOT_FOUND),
        }
        reply(
            StatusCode::OK,
            json!({"state":e.state(),"in_flight":e.pending()}),
        )
    }
    async fn handle(self: Arc<Self>, req: Request<Incoming>) -> Response<Body> {
        let path = req.uri().path();
        if path.starts_with("/_cluster/nodes/") {
            return self.control(req).await;
        }
        let messages = server::anthropic::is_messages(path);
        if let Some(r) = self.access.rejection(req.headers(), messages) {
            return r.map(|body| body.map_err(|e| match e {}).boxed_unsync());
        }
        let error = |code, message: &str| {
            reply(
                code,
                json!({"type":"error","error":{"message":message,"type":if code==StatusCode::SERVICE_UNAVAILABLE{"overloaded_error"}else{"invalid_request_error"}}}),
            )
        };
        match (req.method(), path) {
            (&Method::GET, "/health") => {
                let ok = self
                    .fleet
                    .lock()
                    .unwrap()
                    .values()
                    .any(|e| e.state() == "online");
                return if ok {
                    reply(StatusCode::OK, json!({"status":"ok"}))
                } else {
                    error(StatusCode::SERVICE_UNAVAILABLE, "no healthy nodes")
                };
            }
            (&Method::GET, "/_cluster/status" | "/v1/status" | "/status") => {
                let snapshot = self.snapshot();
                let mut result = summary(&snapshot);
                result["shared_prefill"] = self.shared.status(&snapshot);
                if let Some(origin) = &self.iroh_origin {
                    result["iroh_origin"] = json!(origin);
                }
                result["model_sizes"] = json!(self.model_sizes);
                return reply(StatusCode::OK, result);
            }
            (&Method::GET, "/v1/models") => {
                return reply(StatusCode::OK, catalog(&self.snapshot()))
            }
            (
                &Method::POST,
                "/v1/chat/completions"
                | "/v1/messages"
                | "/v1/messages/count_tokens"
                | "/v1/completions"
                | "/v1/responses"
                | "/v1/images/generations"
                | "/v1/images/edits"
                | "/v1/audio/speech"
                | "/v1/audio/transcriptions",
            ) => {}
            _ => return error(StatusCode::NOT_FOUND, "unknown endpoint"),
        }
        // Never queue inference on sockets needed for heartbeats and drain.
        let Ok(permit) = self.inference.clone().try_acquire_owned() else {
            return error(StatusCode::SERVICE_UNAVAILABLE, "inference capacity full");
        };
        let (parts, body) = req.into_parts();
        let body = match timeout(
            Duration::from_secs(30),
            Limited::new(body, 32 * 1024 * 1024).collect(),
        )
        .await
        {
            Ok(Ok(b)) => b.to_bytes(),
            Ok(Err(_)) => return error(StatusCode::PAYLOAD_TOO_LARGE, "invalid or oversized body"),
            Err(_) => return error(StatusCode::REQUEST_TIMEOUT, "body timeout"),
        };
        let content_type = parts
            .headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("application/json");
        let multipart = matches!(
            parts.uri.path(),
            "/v1/images/edits" | "/v1/audio/transcriptions"
        ) && content_type.starts_with("multipart/form-data");
        let input = if multipart {
            match server::realtime::multipart_model(content_type, body.clone()).await {
                Ok(model) => Input {
                    model,
                    messages: None,
                    prompt: None,
                    input: None,
                },
                Err(e) => return error(StatusCode::BAD_REQUEST, e),
            }
        } else if let Ok(input) = serde_json::from_slice::<Input>(&body) {
            input
        } else {
            return error(StatusCode::BAD_REQUEST, "expected JSON with model");
        };
        let key = input.key(&parts.headers);
        let requested = input.model;
        let mut actual = &requested;
        let mode = parts
            .headers
            .get("x-oxe-mode")
            .and_then(|s| s.to_str().ok())
            .unwrap_or("");
        let prefix = Prefix::build(&body, parts.uri.path(), actual, mode);
        // A stale first-message pin must not outlive a long-prompt eviction.
        let key = key.filter(|_| prefix.is_none() || parts.headers.contains_key("x-oxe-session"));
        let mut ids = self.candidates(actual, key, prefix.as_ref());
        if ids.is_empty() && !multipart {
            if let Some(f) = self.fallbacks.get(actual) {
                for m in f.models() {
                    ids = self.candidates(m, key, None);
                    if !ids.is_empty() {
                        actual = m;
                        break;
                    }
                }
            }
        }
        if ids.is_empty() {
            let reports = self.snapshot();
            let missing = reports
                .iter()
                .filter(|r| !r.healthy && (r.models.is_empty() || r.models.contains(actual)))
                .map(|r| format!("{} ({})", r.name, r.state))
                .collect::<Vec<_>>();
            return if !missing.is_empty() {
                error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    &format!(
                        "model unavailable: {actual}; offline or sleeping hosts: {}",
                        missing.join(", ")
                    ),
                )
            } else if self.fallbacks.contains_key(actual) || self.join.is_some() {
                error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "no online replica for this model or configured fallback",
                )
            } else {
                error(StatusCode::NOT_FOUND, "unknown model")
            };
        }
        let fallback = actual != &requested;
        let body = if fallback {
            // Replace only the top-level value, preserving large prompts and number precision.
            #[derive(Deserialize)]
            struct Target<'a> {
                #[serde(borrow)]
                model: &'a serde_json::value::RawValue,
            }
            let Ok(target) = serde_json::from_slice::<Target>(&body) else {
                return error(StatusCode::BAD_REQUEST, "expected a JSON object");
            };
            let raw = target.model.get();
            let start = raw.as_ptr() as usize - body.as_ptr() as usize;
            let mut buf = Vec::with_capacity(body.len() + actual.len() * 2);
            buf.extend_from_slice(&body[..start]);
            serde_json::to_writer(&mut buf, actual).unwrap();
            buf.extend_from_slice(&body[start + raw.len()..]);
            Bytes::from(buf)
        } else {
            body
        };
        for node in ids {
            let Some(pending) = self.reserve(&node, actual) else {
                continue;
            };
            if !fallback && parts.uri.path() == "/v1/completions" && matches!(mode, "" | "strict") {
                if let Some(response) = self.greedy(&node, actual, &body).await {
                    return response;
                }
            }
            let mut request = Request::post(parts.uri.path_and_query().unwrap().as_str())
                .header(header::CONTENT_TYPE, content_type)
                .body(Full::new(body.clone()))
                .unwrap();
            for name in crate::serve_cmd::FORWARD_HEADERS
                .iter()
                .map(|h| h.0)
                .chain(["anthropic-version", "anthropic-beta", "accept"])
            {
                for value in parts.headers.get_all(name) {
                    request.headers_mut().append(name, value.clone());
                }
            }
            let (r, driver) = match timeout(Duration::from_secs(600), send(&node, request)).await {
                Ok(Ok(pair)) => pair,
                Ok(Err(Failure::Connect)) => continue,
                Ok(Err(Failure::Submitted)) => {
                    return error(StatusCode::BAD_GATEWAY, "upstream response failed")
                }
                Err(_) => return error(StatusCode::GATEWAY_TIMEOUT, "upstream response timeout"),
            };
            if r.status() == StatusCode::SERVICE_UNAVAILABLE {
                continue;
            }
            if let Some(k) = key.filter(|_| r.status().is_success()) {
                let mut pins = self.affinity.lock().unwrap();
                if pins.len() >= 4096 {
                    pins.clear()
                }
                pins.insert(k, Arc::downgrade(&node));
            }
            let (head, body) = r.into_parts();
            let mut out = Response::builder().status(head.status);
            if fallback {
                out = out
                    .header("X-Oxe-Fallback-From", &requested)
                    .header("X-Oxe-Fallback-Model", actual);
            }
            for name in [
                "content-type",
                "cache-control",
                "x-request-id",
                "request-id",
                "retry-after",
                "x-accel-buffering",
                "content-encoding",
            ] {
                if let Some(v) = head.headers.get(name) {
                    out = out.header(name, v);
                }
            }
            let stream = futures_util::stream::unfold(
                (body, driver, pending, permit),
                |(mut body, driver, pending, permit)| async move {
                    let frame = body.frame().await?;
                    Some((frame, (body, driver, pending, permit)))
                },
            );
            return out.body(StreamBody::new(stream).boxed_unsync()).unwrap();
        }
        error(
            StatusCode::SERVICE_UNAVAILABLE,
            "all model hosts unavailable",
        )
    }
}

async fn serve(
    address: SocketAddr,
    keys: Vec<Vec<u8>>,
    nodes: Vec<Node>,
    join: Option<String>,
    fallbacks: BTreeMap<String, Fallback>,
    model_sizes: BTreeMap<String, Size>,
    (listen, shared): (Option<(&'static mesh::Mesh, Vec<iroh::EndpointId>)>, bool),
) -> std::io::Result<()> {
    let listener = TcpListener::bind(address).await?;
    let address = listener.local_addr()?;
    let router = Arc::new(Router {
        shared: shared::Policy::new(shared),
        iroh_origin: listen.as_ref().map(|(m, _)| m.origin()),
        inference: Arc::new(tokio::sync::Semaphore::new(INFERENCE_LIMIT)),
        fleet: Mutex::new(
            nodes
                .into_iter()
                .map(|n| (n.name.clone(), Entry::new(n, None)))
                .collect(),
        ),
        join,
        fallbacks,
        model_sizes,
        affinity: Mutex::default(),
        access: ClientAccess {
            keys,
            loopback_port: address.ip().is_loopback().then_some(address.port()),
        },
    });
    if let Some((mesh, peers)) = listen {
        mesh::IrohListener::Master(router.clone(), address).start(mesh, peers);
    }
    router.refresh().await;
    let poll = router.clone();
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(1)).await;
            poll.refresh().await;
        }
    });
    eprintln!("oxe cluster listening on http://{address}");
    let slots = Arc::new(tokio::sync::Semaphore::new(CONNECTION_LIMIT));
    loop {
        let permit = slots.clone().acquire_owned().await.unwrap();
        let (socket, _) = listener.accept().await?;
        let router = router.clone();
        tokio::spawn(async move {
            let _permit = permit;
            serve_http(socket, router, None).await;
        });
    }
}

async fn serve_http<T: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin>(
    socket: T,
    router: Arc<Router>,
    mesh_addr: Option<SocketAddr>,
) {
    let service = service_fn(move |mut req: Request<Incoming>| {
        // The endpoint key denotes this listener even on an ephemeral port.
        if let (Some(addr), Some(origin)) = (mesh_addr, &router.iroh_origin) {
            let mut hosts = req.headers().get_all(header::HOST).iter();
            if let (Some(host), None) = (hosts.next(), hosts.next()) {
                if origin.split_once("://").is_some_and(|(_, id)| host == id) {
                    req.headers_mut()
                        .insert(header::HOST, addr.to_string().parse().unwrap());
                }
            }
        }
        let router = router.clone();
        async move { Ok::<_, Infallible>(router.handle(req).await) }
    });
    let _ = hyper::server::conn::http1::Builder::new()
        .half_close(mesh_addr.is_some())
        .keep_alive(false)
        .timer(hyper_util::rt::TokioTimer::new())
        .header_read_timeout(Duration::from_secs(5))
        .serve_connection(TokioIo::new(socket), service)
        .await;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(name: &str, free: u64, speed: u32) -> Report {
        Report {
            name: name.into(),
            healthy: true,
            available_memory_bytes: Some(free),
            throughput: speed,
            models: vec!["test".into()],
            ..Default::default()
        }
    }

    #[test]
    fn fleet_report_round_trips_optional_telemetry() {
        let mut report = node("worker", 4, 1);
        let legacy = json!(report);
        assert!(serde_json::from_value::<Report>(legacy)
            .unwrap()
            .transport
            .is_none());
        report.total_memory_bytes = Some(16);
        for link in ["direct", "relay"] {
            report.transport = Some(link.into());
            let wire = summary(std::slice::from_ref(&report));
            assert_eq!(wire["nodes"][0]["transport"], link);
            assert_eq!(wire["nodes"][0]["total_memory_bytes"], 16);
        }
    }

    #[test]
    fn mesh_summary_excludes_standalone_and_private_details() {
        let local = node("local", 0, 1);
        let mut remote = node("remote", 0, 1);
        remote.lease_ttl_secs = Some(15);
        remote.state = "online".into();
        let report = summary(&[local, remote]);
        assert_eq!(
            report["mesh_peers"],
            json!([{"healthy":true,"state":"online"}])
        );
        assert_eq!(report["total"], 2);
    }
    #[test]
    fn fleet_catalog_requires_consistent_route_identity() {
        for (kind, mode) in [("image", "fast"), ("audio", "strict"), ("text", "turbo")] {
            let row = json!({"kind":kind,"mode":mode,"base_id":"base"});
            let mut a = node("one", 0, 1);
            a.models.clear();
            a.record_route("custom".into(), &row);
            let mut b = a.clone();
            let result = catalog(&[a.clone(), b.clone()]);
            for key in ["kind", "mode", "base_id"] {
                assert_eq!(result["data"][0][key], row[key]);
                b.routes.get_mut("custom").unwrap()[key] = json!("different");
                assert_eq!(catalog(&[a.clone(), b.clone()])["data"], json!([]));
                b = a.clone();
            }
            b.record_route("custom".into(), &json!({}));
            assert_eq!(catalog(&[b])["data"], json!([]));
        }
    }

    #[test]
    fn tunnel_host_matches_worker_listener() {
        let uri = "http://127.0.0.1:18090".parse().unwrap();
        let check = |configured| {
            let host = worker_host(&uri, configured).unwrap();
            oxe_supervisor::client_auth::check_host(std::iter::once(host.as_bytes()), 8090, &[])
        };
        assert_eq!(worker_host(&uri, None).unwrap(), "127.0.0.1:18090");
        assert!(check(None).is_err());
        for host in ["127.0.0.1:8090", "localhost:8090", "[::1]:8090"] {
            assert!(check(Some(host)).is_ok());
        }
        for bad in [
            "",
            " ",
            "a:b",
            "a:",
            "a:65536",
            "a:0",
            "a@b",
            "a@",
            "a/b",
            "http://a",
            "[::1]extra",
            "a\r\nX: injected",
            "a\tb",
        ] {
            assert!(worker_host(&uri, Some(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn split_respects_speed_capacity_and_rounding() {
        let a = node("a", 800, 2);
        let b = node("b", 800, 1);
        let nodes = [&a, &b];
        let ranges = split(
            &nodes,
            Size {
                required_bytes: 900,
                layers: 9,
            },
        )
        .unwrap();
        assert_eq!(
            ranges,
            json!([{"node":"a","start":0,"end":6,"bytes":600},
                                 {"node":"b","start":6,"end":9,"bytes":300}])
            .as_array()
            .unwrap()
            .clone()
        );
        let capped = split(
            &nodes,
            Size {
                required_bytes: 1499,
                layers: 15,
            },
        )
        .unwrap();
        assert_eq!(capped[0]["end"], 8);
        assert_eq!(capped[1]["end"], 15);
        for (required_bytes, layers) in [(1601, 16), (1, u32::MAX), (u64::MAX, 2), (99, 0)] {
            assert!(split(
                &nodes,
                Size {
                    required_bytes,
                    layers
                }
            )
            .is_none());
        }
    }

    #[test]
    fn placement_residency_load_and_memory() {
        let mut a = node("warm", 100, 1);
        let mut b = node("cold", 500, 3);
        let size = Some(Size {
            required_bytes: 400,
            layers: 4,
        });
        a.loaded_models.push("test".into());
        assert!(a.resident("test:strict"));
        assert!(!a.hosts("test:strict"));
        assert!(a.rank("test", 0, false) < b.rank("test", 0, false));
        assert!(a.rank("test", 0, false) > b.rank("test", 0, true));
        b.max_concurrent = Some(1);
        assert!(a.rank("test", 0, false) < b.rank("test", 1, true));
        a.queued_requests = 1;
        assert!(a.rank("test", 0, true) > b.rank("test", 0, false));
        a.loaded_models.clear();
        let p = plan(&[a, b], "test", size);
        assert_eq!(p["primary"], "cold");
        assert_eq!(p["replicas"], json!([]));
    }

    #[test]
    fn affinity_scoped_to_model_and_first_message() {
        let key = |s: &str| {
            serde_json::from_str::<Input>(s)
                .unwrap()
                .key(&hyper::HeaderMap::new())
                .unwrap()
        };
        let first = key(r#"{"model":"a","messages":[{"content":"first"}]}"#);
        assert_eq!(
            first,
            key(r#"{"model":"a","messages":[{"content":"first"},{"content":"second"}]}"#)
        );
        assert_ne!(
            first,
            key(r#"{"model":"b","messages":[{"content":"first"}]}"#)
        );
        assert_ne!(
            first,
            key(r#"{"model":"a","messages":[{"content":"other"}]}"#)
        );
    }
}
