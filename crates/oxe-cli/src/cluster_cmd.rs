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
    net::SocketAddr,
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex, RwLock,
    },
    time::{Duration, Instant},
};
use tokio::{
    net::{TcpListener, TcpStream},
    time::timeout,
};

const HELP: &str = "oxe cluster probe|status [--json]
oxe cluster plan MODEL [--json]
oxe cluster serve [--listen 127.0.0.1:8095] [--allow-remote] [--api-key-file PATH]
All commands accept --config PATH (default ~/.config/oxe/cluster.toml) and --nodes URL[=HOST],...
For tunnels use --nodes http://127.0.0.1:18090=127.0.0.1:8090
See docs/CLUSTER.md for node credentials and model sizing.";

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    nodes: BTreeMap<String, NodeConfig>,
    models: BTreeMap<String, Size>,
}
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct NodeConfig {
    url: String,
    host: Option<String>,
    api_key: Option<String>,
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
struct Node {
    name: String,
    cfg: NodeConfig,
    uri: Uri,
    host: header::HeaderValue,
    auth: Option<header::HeaderValue>,
    pending: AtomicUsize,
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

pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args.iter().any(|a| matches!(a.as_str(), "--help" | "-h")) {
        println!("{HELP}");
        return Ok(());
    }
    let cmd = args[0].as_str();
    let mut args = args[1..].iter();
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
    let mut remote = false;
    while let Some(a) = args.next() {
        let mut value = || {
            args.next()
                .filter(|s| !s.starts_with("--"))
                .ok_or_else(|| format!("missing value for {a}"))
        };
        match a.as_str() {
            "--json" if cmd != "serve" => json = true,
            "--config" => config = Some(PathBuf::from(value()?)),
            "--nodes" => urls.extend(value()?.split(',')),
            "--listen" if cmd == "serve" => {
                address = value()?.parse().map_err(|_| "invalid listen address")?
            }
            "--api-key-file" if cmd == "serve" => key_file = Some(value()?.clone()),
            "--allow-remote" if cmd == "serve" => remote = true,
            _ => return Err(HELP.into()),
        }
    }
    let path = config.or_else(|| {
        urls.is_empty().then(|| {
            std::env::var_os("XDG_CONFIG_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".config")
                })
                .join("oxe/cluster.toml")
        })
    });
    let mut cfg = Config::default();
    if let Some(path) = path {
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
    if !(1..=32).contains(&cfg.nodes.len()) {
        return Err("configure 1 to 32 nodes".into());
    }
    let mut nodes = Vec::new();
    for (name, mut c) in cfg.nodes {
        let uri = c.url.parse::<Uri>().map_err(|_| "invalid node URL")?;
        if uri.scheme_str() != Some("http")
            || uri.host().is_none()
            || uri.authority().unwrap().as_str().contains('@')
            || uri.path() != "/"
            || uri.query().is_some()
        {
            return Err("expected http://host[:port] without credentials or path".into());
        }
        let host = worker_host(&uri, c.host.as_deref())?;
        let auth = if let Some(key) = c.api_key.take() {
            if key.trim().is_empty() {
                return Err("empty node key".into());
            }
            let mut h = header::HeaderValue::from_str(&format!("Bearer {}", key.trim()))
                .map_err(|_| "invalid node key")?;
            h.set_sensitive(true);
            Some(h)
        } else {
            None
        };
        nodes.push(Node {
            name,
            cfg: c,
            uri,
            host,
            auth,
            pending: AtomicUsize::new(0),
        });
    }
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?
        .block_on(async {
            if cmd == "serve" {
                let keys = oxe_supervisor::client_auth::load_keys(key_file, "oxe cluster serve")?;
                if !address.ip().is_loopback() && (!remote || keys.is_empty()) {
                    return Err("non-loopback requires --allow-remote and --api-key-file".into());
                }
                return serve(address, keys, nodes).await.map_err(|e| e.to_string());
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
    mut req: Request<Full<Bytes>>,
) -> Result<(Response<Incoming>, Driver), Failure> {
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
    timeout(Duration::from_secs(2), async {
        let (r, _driver) = send(node, Request::get(path).body(Full::default()).ok()?)
            .await
            .ok()?;
        if !r.status().is_success() {
            return Some((Value::Null, start.elapsed().as_micros() as u64));
        }
        let b = Limited::new(r.into_body(), 256 * 1024)
            .collect()
            .await
            .ok()?
            .to_bytes();
        let v: Value = serde_json::from_slice(&b).ok()?;
        Some((v, start.elapsed().as_micros() as u64))
    })
    .await
    .ok()
    .flatten()
}

const MODEL_LIMITS: [&str; 3] = ["context_window", "context_length", "max_output"];

#[derive(Serialize, Default)]
struct Report {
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
    rtt_ms: Option<f64>,
    priority: i32,
    throughput: u32,
    role: Option<String>,
    tags: Vec<String>,
    #[serde(skip)]
    sizes: BTreeMap<String, Size>,
    #[serde(skip)]
    limits: BTreeMap<String, BTreeMap<&'static str, u64>>,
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
    let mut r = Report {
        name: node.name.clone(),
        reachable,
        healthy: h.is_object()
            && matches!(
                h["status"].as_str(),
                None | Some("ok" | "healthy" | "ready")
            ),
        platform: string("platform").or_else(|| string("os")),
        silicon: string("silicon").or_else(|| string("chip")),
        active_model: string("active_model"),
        active_streams: num("active_streams")
            .or_else(|| num("active_requests"))
            .unwrap_or(0),
        queued_requests: num("queued_requests").unwrap_or(0),
        max_concurrent: num("max_concurrent"),
        available_memory_bytes: num("available_memory_bytes")
            .or_else(|| num("available_bytes"))
            .or_else(|| num("mem_available_bytes")),
        rtt_ms,
        priority: node.cfg.priority,
        role: node.cfg.role.clone(),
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
            r.models.push(m);
        }
    }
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
    json!({"nodes":reports,"healthy":healthy.clone().count(),"total":reports.len(),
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
            r.models.join(",")
        );
    }
    if let Some(p) = result.get("plan") {
        println!(
            "{}\nPrimary: {}  Replicas: {}",
            p["diagnostic"].as_str().unwrap(),
            p["primary"].as_str().unwrap_or("-"),
            p["replicas"]
        );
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
    fn rank(&self, m: &str, pending: u64, sticky: bool) -> impl Ord {
        use std::cmp::Reverse;
        let load = self.active_streams.max(pending);
        let busy =
            self.queued_requests > 0 || self.max_concurrent.is_some_and(|limit| load >= limit);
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
    hosts.sort_by_key(|r| {
        (
            !r.resident(m),
            r.available_memory_bytes.is_none(),
            r.rank(m, 0, false),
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
       "diagnostic":diagnostic,"size":size,"split":ranges})
}

type Body = UnsyncBoxBody<Bytes, hyper::Error>;
type Key = [u8; 32];
struct Router {
    nodes: Vec<Node>,
    reports: RwLock<Vec<Report>>,
    affinity: Mutex<HashMap<Key, usize>>,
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
fn catalog(reports: &[Report]) -> Value {
    let mut models = BTreeMap::<_, Vec<_>>::new();
    for r in reports.iter().filter(|r| r.healthy) {
        for m in &r.models {
            models.entry(m).or_default().push(r);
        }
    }
    let data = models
        .into_iter()
        .map(|(id, replicas)| {
            let nodes: Vec<_> = replicas.iter().map(|r| &r.name).collect();
            let mut row =
                json!({"id":id,"object":"model","owned_by":"oxe","created":0,"nodes":nodes});
            for key in MODEL_LIMITS {
                if let Some(limit) = replicas
                    .iter()
                    .filter_map(|r| r.limits.get(id)?.get(key))
                    .min()
                {
                    row[key] = json!(limit);
                }
            }
            row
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
struct Pending(Arc<Router>, usize);
impl Drop for Pending {
    fn drop(&mut self) {
        self.0.nodes[self.1].pending.fetch_sub(1, Ordering::Relaxed);
    }
}
impl Router {
    fn candidates(&self, m: &str, key: Option<Key>) -> Vec<usize> {
        let pin = key.and_then(|k| self.affinity.lock().unwrap().get(&k).copied());
        let reports = self.reports.read().unwrap();
        let mut ids: Vec<_> = (0..reports.len())
            .filter(|&i| reports[i].hosts(m))
            .collect();
        ids.sort_by_cached_key(|&i| {
            reports[i].rank(
                m,
                self.nodes[i].pending.load(Ordering::Relaxed) as u64,
                pin == Some(i),
            )
        });
        ids
    }
    async fn handle(self: Arc<Self>, req: Request<Incoming>) -> Response<Body> {
        let path = req.uri().path();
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
                let ok = self.reports.read().unwrap().iter().any(|r| r.healthy);
                return if ok {
                    reply(StatusCode::OK, json!({"status":"ok"}))
                } else {
                    error(StatusCode::SERVICE_UNAVAILABLE, "no healthy nodes")
                };
            }
            (&Method::GET, "/_cluster/status") => {
                return reply(StatusCode::OK, summary(&self.reports.read().unwrap()))
            }
            (&Method::GET, "/v1/models") => {
                return reply(StatusCode::OK, catalog(&self.reports.read().unwrap()))
            }
            (
                &Method::POST,
                "/v1/chat/completions"
                | "/v1/messages"
                | "/v1/messages/count_tokens"
                | "/v1/completions"
                | "/v1/responses"
                | "/v1/images/generations",
            ) => {}
            _ => return error(StatusCode::NOT_FOUND, "unknown endpoint"),
        }
        let (parts, body) = req.into_parts();
        let body = match timeout(
            Duration::from_secs(30),
            Limited::new(body, 8 * 1024 * 1024).collect(),
        )
        .await
        {
            Ok(Ok(b)) => b.to_bytes(),
            Ok(Err(_)) => return error(StatusCode::PAYLOAD_TOO_LARGE, "invalid or oversized body"),
            Err(_) => return error(StatusCode::REQUEST_TIMEOUT, "body timeout"),
        };
        let Ok(input) = serde_json::from_slice::<Input>(&body) else {
            return error(StatusCode::BAD_REQUEST, "expected JSON with model");
        };
        let key = input.key(&parts.headers);
        let ids = self.candidates(&input.model, key);
        if ids.is_empty() {
            return if self.reports.read().unwrap().iter().any(|r| !r.healthy) {
                error(StatusCode::SERVICE_UNAVAILABLE, "model unavailable")
            } else {
                error(StatusCode::NOT_FOUND, "unknown model")
            };
        }
        for i in ids {
            let node = &self.nodes[i];
            node.pending.fetch_add(1, Ordering::Relaxed);
            let pending = Pending(self.clone(), i);
            let mut request = Request::post(parts.uri.path_and_query().unwrap().as_str())
                .header(header::CONTENT_TYPE, "application/json")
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
            let (r, driver) = match timeout(Duration::from_secs(600), send(node, request)).await {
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
                pins.insert(k, i);
            }
            let (head, body) = r.into_parts();
            let mut out = Response::builder().status(head.status);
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
                (body, driver, pending),
                |(mut body, driver, pending)| async move {
                    let frame = body.frame().await?;
                    Some((frame, (body, driver, pending)))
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

async fn serve(address: SocketAddr, keys: Vec<Vec<u8>>, nodes: Vec<Node>) -> std::io::Result<()> {
    let listener = TcpListener::bind(address).await?;
    let address = listener.local_addr()?;
    let router = Arc::new(Router {
        reports: RwLock::new(discover(&nodes).await),
        nodes,
        affinity: Mutex::default(),
        access: ClientAccess {
            keys,
            loopback_port: address.ip().is_loopback().then_some(address.port()),
        },
    });
    let poll = router.clone();
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(1)).await;
            let reports = discover(&poll.nodes).await;
            *poll.reports.write().unwrap() = reports;
        }
    });
    eprintln!("oxe cluster listening on http://{address}");
    let slots = Arc::new(tokio::sync::Semaphore::new(32));
    loop {
        let permit = slots.clone().acquire_owned().await.unwrap();
        let (socket, _) = listener.accept().await?;
        let router = router.clone();
        tokio::spawn(async move {
            let _permit = permit;
            let service = service_fn(move |req| {
                let router = router.clone();
                async move { Ok::<_, Infallible>(router.handle(req).await) }
            });
            let _ = hyper::server::conn::http1::Builder::new()
                .keep_alive(false)
                .timer(hyper_util::rt::TokioTimer::new())
                .header_read_timeout(Duration::from_secs(10))
                .serve_connection(TokioIo::new(socket), service)
                .await;
        });
    }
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
