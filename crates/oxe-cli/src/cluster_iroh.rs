//! One endpoint per CLI process, one HTTP/1 exchange per QUIC stream.
use super::*;
use iroh::{
    address_lookup::MemoryLookup,
    endpoint::{presets, Connection, QuicTransportConfig, RecvStream, SendStream},
    Endpoint, EndpointAddr, EndpointId, RelayMode, SecretKey,
};
use nix::{libc, unistd::geteuid};
use std::{
    fs::OpenOptions,
    future::IntoFuture,
    io::{self, Read, Write},
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::Path,
    sync::{LazyLock, OnceLock},
};
use tempfile::NamedTempFile;
use tokio::sync::{Mutex as AsyncMutex, OnceCell, Semaphore};

pub(crate) const ALPN: &[u8] = b"oxe/cluster/1";
const CACHE_LIMIT: usize = 128;
type Stream = tokio::io::Join<RecvStream, SendStream>;

fn private_read(path: &Path, limit: u64) -> io::Result<Vec<u8>> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() || meta.uid() != geteuid().as_raw() || meta.mode() & 0o077 != 0 {
        return Err(io::Error::other(
            "expected a private, owned regular file (0600)",
        ));
    }
    let mut data = Vec::new();
    file.take(limit + 1).read_to_end(&mut data)?;
    if data.len() as u64 > limit {
        return Err(io::Error::other("file too large"));
    }
    Ok(data)
}

fn temporary(path: &Path, bytes: &[u8]) -> io::Result<NamedTempFile> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(dir)?;
    let mut file = NamedTempFile::new_in(dir)?;
    file.write_all(bytes)?;
    file.as_file().sync_all()?;
    Ok(file)
}

fn load_or_create_key(path: &Path) -> io::Result<SecretKey> {
    let read = || -> io::Result<SecretKey> {
        let bytes = private_read(path, 4096)?;
        Ok(SecretKey::from_bytes(bytes.as_slice().try_into().map_err(
            |_| io::Error::other("expected 32-byte iroh key"),
        )?))
    };
    match read() {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let secret = SecretKey::generate();
            match temporary(path, &secret.to_bytes())?.persist_noclobber(path) {
                Ok(_) => Ok(secret),
                Err(e) if e.error.kind() == io::ErrorKind::AlreadyExists => read(),
                Err(e) => Err(e.error),
            }
        }
        other => other,
    }
}

fn addresses(path: &Path) -> Vec<EndpointAddr> {
    private_read(path, 512 * 1024)
        .ok()
        .and_then(|b| serde_json::from_slice::<Vec<EndpointAddr>>(&b).ok())
        .filter(|v| v.len() <= CACHE_LIMIT)
        .unwrap_or_default()
}

fn remember(path: &Path, addr: EndpointAddr) -> io::Result<()> {
    fs::create_dir_all(path.parent().unwrap())?;
    let lock = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path.with_extension("lock"))?;
    lock.lock()?;
    let mut entries = addresses(path);
    entries.retain(|a| a.id != addr.id);
    entries.insert(0, addr);
    entries.truncate(CACHE_LIMIT);
    temporary(path, &serde_json::to_vec(&entries)?)?.persist(path)?;
    Ok(())
}

const OX_RELAY: &str = "https://relay-hel1.oxstack.eu";
const OX_GATE: &str = "https://gate.oxstack.eu";
const ENROLLMENT_CONTEXT: &str = "ox-relay-gate/enroll/1";
const DAY_MS: i64 = 86_400_000;

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

// RFC 4648 URL_SAFE_NO_PAD for a fixed-size Ed25519 signature.
fn signature_text(signature: [u8; 64]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut result = String::with_capacity(86);
    let mut bits = 0u16;
    let mut pending = 0;
    for byte in signature {
        bits = (bits << 8) | u16::from(byte);
        pending += 8;
        while pending >= 6 {
            pending -= 6;
            result.push(ALPHABET[usize::from((bits >> pending) & 63)] as char);
        }
    }
    result.push(ALPHABET[usize::from((bits << 4) & 63)] as char);
    result
}

fn enrollment(key: &SecretKey, issued_at: i64) -> Value {
    let id = key.public().to_string();
    let message = format!("{ENROLLMENT_CONTEXT}\noxe\n{id}\n{issued_at}");
    let signature = signature_text(key.sign(message.as_bytes()).to_bytes());
    json!({"app":"oxe","endpointId":id,"issuedAt":issued_at,"signature":signature})
}

fn gate_url(raw: &str, local: bool) -> Result<String, String> {
    let url = raw.parse::<Uri>().map_err(|_| "invalid gate URL")?;
    let authority = url.authority().ok_or("missing gate host")?;
    let loopback = authority
        .host()
        .trim_matches(['[', ']'])
        .parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback());
    if authority.as_str().contains('@')
        || url.query().is_some()
        || raw.contains('#')
        || (local && !loopback)
        || !(url.scheme_str() == Some("https") || (loopback && url.scheme_str() == Some("http")))
    {
        return Err("expected HTTPS gate or loopback mock URL".into());
    }
    Ok(format!("{}/v1/enroll", raw.trim_end_matches('/')))
}

fn enroll(key: &SecretKey, url: &str, cache: &Path) -> Result<i64, String> {
    let now = now_ms();
    if let Some(saved) = private_read(cache, 4096)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
    {
        if saved["gate"] == url {
            if let Some(until) = saved["admittedUntil"]
                .as_i64()
                .filter(|v| *v > now + DAY_MS)
            {
                return Ok(until);
            }
        }
    }
    let mut response = ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .timeout_global(Some(Duration::from_secs(3)))
        .build()
        .new_agent()
        .post(url)
        .header("Content-Type", "application/json")
        .send(enrollment(key, now).to_string())
        .map_err(|e| e.to_string())?;
    if !response.status().is_success() {
        return Err(format!("gate returned {}", response.status()));
    }
    let bytes = response
        .body_mut()
        .with_config()
        .limit(4096)
        .read_to_vec()
        .map_err(|e| e.to_string())?;
    let reply: Value = serde_json::from_slice(&bytes).map_err(|_| "invalid gate response")?;
    let until = reply["admittedUntil"]
        .as_i64()
        .filter(|v| reply["status"] == "admitted" && *v > now_ms())
        .ok_or("missing or expired gate admission")?;
    let state = json!({"gate":url,"admittedUntil":until}).to_string();
    if let Err(e) =
        temporary(cache, state.as_bytes()).and_then(|file| file.persist(cache).map_err(|e| e.error))
    {
        eprintln!("warning: could not cache Helsinki admission: {e}");
    }
    Ok(until)
}

async fn fallback(endpoint: &Endpoint) {
    for config in RelayMode::Default.relay_map().relays::<Vec<_>>() {
        endpoint.insert_relay(config.url.clone(), config).await;
    }
    endpoint.remove_relay(&OX_RELAY.parse().unwrap()).await;
}

// All dials share one identity. Only the worker contacts the gate, even if
// the dial that started it is cancelled while the blocking request runs.
#[derive(Default)]
struct Admission {
    admitted_until: i64,
    last_attempt: Option<tokio::time::Instant>,
    consecutive_failures: u32,
}

impl Admission {
    fn next_attempt(&self) -> tokio::time::Instant {
        let now = tokio::time::Instant::now();
        let until_renewal = self.admitted_until - now_ms() - DAY_MS;
        if self.consecutive_failures == 0 || until_renewal > 0 {
            return now + Duration::from_millis(until_renewal.clamp(60_000, DAY_MS) as u64);
        }
        let seconds = match self.consecutive_failures {
            1 => 5,
            2 => 10,
            3 => 30,
            _ => 60,
        };
        self.last_attempt.unwrap_or(now) + Duration::from_secs(seconds)
    }

    async fn refresh(&mut self, key: SecretKey, url: String, cache: PathBuf) {
        let result = tokio::task::spawn_blocking(move || enroll(&key, &url, &cache))
            .await
            .map_err(|e| e.to_string())
            .and_then(|result| result);
        self.last_attempt = Some(tokio::time::Instant::now());
        match result {
            Ok(until) => {
                self.admitted_until = until;
                self.consecutive_failures = 0;
            }
            Err(e) => {
                self.consecutive_failures = self.consecutive_failures.saturating_add(1);
                if self.admitted_until > now_ms() {
                    eprintln!("warning: Helsinki renewal failed ({e})");
                    return;
                }
                eprintln!("warning: Helsinki enrollment failed ({e}), falling back to public relays or direct UDP");
                if self.admitted_until != 0 {
                    self.admitted_until = 0;
                    if let Some(mesh) = MESH.get().filter(|m| m.ox && !m.local) {
                        fallback(&mesh.endpoint).await;
                    }
                }
            }
        }
    }
}

static ADMISSION: LazyLock<AsyncMutex<Admission>> = LazyLock::new(AsyncMutex::default);

async fn ensure_admission(
    state: &'static AsyncMutex<Admission>,
    key: &SecretKey,
    url: String,
    cache: PathBuf,
) -> bool {
    let mut admission = state.lock().await;
    if admission.last_attempt.is_some() {
        return admission.admitted_until > now_ms();
    }
    // Hand off the lock so concurrent callers wait for the same first result.
    let key = key.clone();
    tokio::spawn(async move {
        loop {
            if admission.admitted_until <= now_ms() + DAY_MS {
                admission
                    .refresh(key.clone(), url.clone(), cache.clone())
                    .await;
            }
            let next = admission.next_attempt();
            drop(admission);
            tokio::time::sleep_until(next).await;
            admission = state.lock().await;
        }
    });
    state.lock().await.admitted_until > now_ms()
}

async fn admitted(key: &SecretKey, local: bool) -> bool {
    let raw = match std::env::var("OXE_CLUSTER_GATE_URL") {
        Ok(url) => url,
        Err(_) if local => return true,
        Err(_) => OX_GATE.to_owned(),
    };
    match gate_url(&raw, local).and_then(|url| directory().map(|dir| (url, dir))) {
        Ok((url, dir)) => {
            let cache = dir.join(format!("iroh-admission-{}.json", key.public()));
            ensure_admission(&ADMISSION, key, url, cache).await
        }
        Err(e) => {
            eprintln!("warning: Helsinki enrollment failed ({e}), falling back to public relays or direct UDP");
            false
        }
    }
}

#[derive(Default)]
enum Relay {
    #[default]
    Auto,
    Ox,
    Public,
    Custom(iroh::RelayUrl),
}

impl Relay {
    fn url(raw: &str) -> Result<Self, String> {
        let url = raw
            .parse::<iroh::RelayUrl>()
            .map_err(|_| "invalid relay URL")?;
        if url.scheme() != "https"
            || url.host().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err("expected HTTPS relay URL".into());
        }
        if url.signature_canonical() == Some(format!("{OX_RELAY}/")) {
            Ok(Self::Ox)
        } else {
            Ok(Self::Custom(url))
        }
    }
}

pub(super) fn peer(raw: &str) -> Result<EndpointId, String> {
    let id = raw
        .strip_prefix("iroh://")
        .or_else(|| raw.strip_prefix("oxe://"))
        .unwrap_or(raw);
    if id.len() != 64
        || !id
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err("expected 64 lowercase hex characters for iroh endpoint ID".into());
    }
    id.parse().map_err(|_| "invalid iroh endpoint ID".into())
}

#[derive(Default)]
pub(super) struct Options {
    pub listen: bool,
    pub allowed: Vec<EndpointId>,
    key: Option<PathBuf>,
    relay: Relay,
}
static OPTIONS: OnceLock<Options> = OnceLock::new();
static MESH: OnceCell<Mesh> = OnceCell::const_new();

pub(super) fn parse(args: &[String]) -> Result<(&'static Options, Vec<String>), String> {
    let mut opt = Options {
        key: std::env::var_os("OXE_CLUSTER_IROH_KEY").map(PathBuf::from),
        ..Default::default()
    };
    let mut rest = Vec::new();
    let mut flags = args.iter();
    while let Some(flag) = flags.next() {
        let mut value = || flags.next().filter(|s| !s.starts_with("--")).ok_or(HELP);
        match flag.as_str() {
            "--iroh" => opt.listen = true,
            "--iroh-key" => opt.key = Some(value()?.into()),
            "--relay" | "--relay-url" => {
                if !matches!(opt.relay, Relay::Auto) {
                    return Err("choose one of --relay or --relay-url".into());
                }
                opt.relay = if flag == "--relay-url" {
                    Relay::url(value()?)?
                } else {
                    match value()?.as_str() {
                        "ox" => Relay::Ox,
                        "public" => Relay::Public,
                        _ => return Err("expected --relay ox|public".into()),
                    }
                };
            }
            "--allow-peer" => opt.allowed.push(peer(value()?)?),
            _ => rest.push(flag.clone()),
        }
    }
    if matches!(opt.relay, Relay::Auto) {
        if let Ok(url) = std::env::var("OXE_CLUSTER_RELAY_URL") {
            opt.relay = Relay::url(&url)?;
        }
    }
    Ok((OPTIONS.get_or_init(|| opt), rest))
}

fn directory() -> Result<PathBuf, String> {
    std::env::var_os("XDG_CONFIG_HOME")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|p| PathBuf::from(p).join(".config")))
        .map(|p| p.join("oxe"))
        .ok_or("missing config directory".into())
}
impl Options {
    pub fn origin(&self, id: EndpointId) -> String {
        origin(id, matches!(self.relay, Relay::Auto | Relay::Ox))
    }

    pub fn secret(&self) -> Result<SecretKey, String> {
        let path = match &self.key {
            Some(p) => p.clone(),
            None => directory()?.join("iroh.key"),
        };
        load_or_create_key(&path).map_err(|e| format!("iroh key: {e}"))
    }
}

fn origin(id: EndpointId, ox: bool) -> String {
    let scheme = if ox { "oxe" } else { "iroh" };
    format!("{scheme}://{id}")
}

struct Cached {
    conn: Connection,
    last_rx: Instant,
    received: u64,
}
type Slot = Arc<tokio::sync::Mutex<Option<Cached>>>;
pub(super) struct Mesh {
    endpoint: Endpoint,
    lookup: MemoryLookup,
    cache: PathBuf,
    local: bool,
    ox: bool,
    pool: Mutex<HashMap<EndpointId, Slot>>,
}
pub(super) async fn mesh(branded: bool) -> Result<&'static Mesh, String> {
    let mesh = MESH.get_or_try_init(|| async {
        let opt = OPTIONS.get().unwrap();
        let local = cfg!(test) || std::env::var("OXE_CLUSTER_IROH_LOCAL").as_deref() == Ok("1");
        let key = opt.secret()?;
        let wants_ox = match opt.relay {
            Relay::Auto => opt.listen || branded,
            Relay::Ox => true,
            Relay::Public | Relay::Custom(_) => false,
        };
        let mut ox = wants_ox && admitted(&key, local).await;
        let cache = directory()?.join("iroh-addrs.json");
        let lookup = MemoryLookup::new();
        let builder = if local {
            Endpoint::builder(presets::Minimal)
                .relay_mode(RelayMode::Disabled)
                .clear_ip_transports()
                .bind_addr("127.0.0.1:0")
                .map_err(|e| e.to_string())?
        } else {
            for addr in addresses(&cache) {
                lookup.add_endpoint_info(addr);
            }
            let mut builder = Endpoint::builder(presets::N0);
            if !opt.listen {
                // A one-shot command may share the running listener's identity.
                // Do not replace its published address with an ephemeral port.
                use iroh::address_lookup::{DnsAddressLookup, PkarrResolver};
                builder = builder
                    .clear_address_lookup()
                    .address_lookup(PkarrResolver::n0_dns())
                    .address_lookup(DnsAddressLookup::n0_dns());
            }
            if ox {
                builder.relay_mode(RelayMode::custom([OX_RELAY.parse().unwrap()]))
            } else if let Relay::Custom(url) = &opt.relay {
                builder.relay_mode(RelayMode::custom([url.clone()]))
            } else {
                builder
            }
        };
        let transport = QuicTransportConfig::builder()
            .stream_receive_window((256u32 * 1024).into())
            .receive_window((2u32 * 1024 * 1024).into())
            .send_window(2 * 1024 * 1024)
            .max_concurrent_uni_streams(0u32.into())
            .max_concurrent_bidi_streams((CONNECTION_LIMIT as u32).into())
            .build();
        let mut builder = builder
            .secret_key(key)
            .transport_config(transport)
            .address_lookup(lookup.clone());
        if opt.listen {
            builder = builder.alpns(vec![ALPN.to_vec()]);
        }
        let endpoint = builder
            .bind()
            .await
            .map_err(|e| format!("iroh bind: {e}"))?;
        if ox && !local && timeout(Duration::from_secs(3), endpoint.online()).await.is_err() {
            eprintln!("warning: Helsinki relay unavailable, falling back to public relays or direct UDP");
            fallback(&endpoint).await;
            ox = false;
        }
        if local && opt.listen {
            let bound = endpoint
                .bound_sockets()
                .into_iter()
                .next()
                .ok_or("missing iroh loopback socket")?;
            let addr = EndpointAddr::new(endpoint.id()).with_ip_addr(bound);
            remember(&cache, addr).map_err(|e| e.to_string())?;
        }
        Ok::<_, String>(Mesh {
            endpoint,
            lookup,
            cache,
            local,
            ox,
            pool: Mutex::default(),
        })
    })
    .await?;
    // A dynamically registered branded worker may arrive after a plain peer.
    if branded && !mesh.ox {
        admitted(mesh.endpoint.secret_key(), mesh.local).await;
    }
    Ok(mesh)
}

impl Mesh {
    pub fn id(&self) -> EndpointId {
        self.endpoint.id()
    }
    pub fn origin(&self) -> String {
        origin(self.id(), self.ox)
    }

    async fn learn(&self, id: EndpointId) {
        if self.local {
            return;
        }
        if let Some(info) = self.endpoint.remote_info(id).await {
            let addr =
                EndpointAddr::from_parts(id, info.into_addrs().take(16).map(|a| a.into_addr()));
            let path = self.cache.clone();
            self.lookup.set_endpoint_info(addr.clone());
            // Hints are optional. A slow disk should not hold up the HTTP request.
            let write = tokio::task::spawn_blocking(move || remember(&path, addr));
            let _ = timeout(Duration::from_millis(100), write).await;
        }
    }

    async fn open(&self, id: EndpointId) -> Option<Stream> {
        // Serialize cold dials per key, never across nodes or response bodies.
        let slot = {
            let mut pool = self.pool.lock().unwrap();
            if pool.len() >= CACHE_LIMIT && !pool.contains_key(&id) {
                let victim = pool
                    .iter()
                    .find(|(_, v)| Arc::strong_count(v) == 1)
                    .map(|(k, _)| *k)?;
                pool.remove(&victim);
                self.lookup.remove_endpoint_info(victim);
            }
            pool.entry(id).or_default().clone()
        };
        let mut entry = slot.lock().await;
        if let Some(c) = entry.as_mut() {
            // Requests to an asleep node must not refresh its liveness.
            let received = c.conn.stats().udp_rx.datagrams;
            let silent = c.last_rx.elapsed() >= Duration::from_millis(7500);
            if c.conn.close_reason().is_none() && (!silent || alive(&c.conn).await) {
                if let Ok((tx, rx)) = c.conn.open_bi().await {
                    if silent || received != c.received {
                        c.last_rx = Instant::now();
                        c.received = received;
                    }
                    return Some(tokio::io::join(rx, tx));
                }
            }
        }
        *entry = None;
        if self.local {
            let addr = addresses(&self.cache).into_iter().find(|a| a.id == id)?;
            self.lookup.set_endpoint_info(addr);
        }
        let conn = self.endpoint.connect(id, ALPN).await.ok()?;
        let (tx, rx) = conn.open_bi().await.ok()?;
        *entry = Some(Cached {
            received: conn.stats().udp_rx.datagrams,
            conn,
            last_rx: Instant::now(),
        });
        drop(entry);
        self.learn(id).await;
        Some(tokio::io::join(rx, tx))
    }
}

// FIN acknowledgment tests reachability without replaying any HTTP request.
async fn alive(conn: &Connection) -> bool {
    timeout(Duration::from_millis(750), async {
        let (mut tx, _rx) = conn.open_bi().await.ok()?;
        tx.finish().ok()?;
        tx.stopped().await.ok()?.is_none().then_some(())
    })
    .await
    .ok()
    .flatten()
    .is_some()
}

// Remove only the pool reference. Active streams retain their own connection.
pub(super) fn forget(id: EndpointId) {
    if let Some(mesh) = MESH.get() {
        mesh.pool.lock().unwrap().remove(&id);
        mesh.lookup.remove_endpoint_info(id);
    }
}

// Report only the path carrying traffic. A relay may remain open after hole punching.
pub(super) fn transport(id: EndpointId) -> Option<String> {
    let slot = MESH.get()?.pool.lock().unwrap().get(&id)?.clone();
    let entry = slot.try_lock().ok()?;
    let conn = &entry.as_ref()?.conn;
    if conn.close_reason().is_some() {
        return None;
    }
    let paths = conn.paths();
    let path = paths.iter().find(|path| path.is_selected())?;
    if path.is_ip() {
        Some("direct".into())
    } else if path.is_relay() {
        Some("relay".into())
    } else {
        None
    }
}

pub(super) fn active() -> bool {
    MESH.initialized()
}

pub(super) async fn shutdown() {
    if let Some(mesh) = MESH.get() {
        mesh.endpoint.close().await;
    }
}

pub(super) async fn open(id: EndpointId, branded: bool) -> Result<Stream, Failure> {
    timeout(Duration::from_secs(5), async {
        mesh(branded).await.ok()?.open(id).await
    })
    .await
    .ok()
    .flatten()
    .ok_or(Failure::Connect)
}

pub(super) enum IrohListener {
    Worker(SocketAddr),
    Master(Arc<Router>, SocketAddr),
}
impl IrohListener {
    pub fn start(self, mesh: &'static Mesh, allowed: Vec<EndpointId>) {
        let listener = Arc::new(self);
        eprintln!("oxe cluster listening on {}", mesh.origin());
        tokio::spawn(async move {
            let connections = Arc::new(Semaphore::new(64));
            let streams = Arc::new(Semaphore::new(CONNECTION_LIMIT));
            let peers = Arc::new(allowed);
            while let Some(incoming) = mesh.endpoint.accept().await {
                let Ok(slot) = connections.clone().try_acquire_owned() else {
                    incoming.refuse();
                    continue;
                };
                let (listener, peers, streams) = (listener.clone(), peers.clone(), streams.clone());
                tokio::spawn(async move {
                    let _slot = slot;
                    let Ok(Ok(conn)) =
                        timeout(Duration::from_secs(8), incoming.into_future()).await
                    else {
                        return;
                    };
                    if !peers.is_empty() && !peers.contains(&conn.remote_id()) {
                        conn.close(1u32.into(), b"UNPAIRED");
                        return;
                    }
                    while let Ok((tx, rx)) = conn.accept_bi().await {
                        let Ok(slot) = streams.clone().try_acquire_owned() else {
                            continue;
                        };
                        let listener = listener.clone();
                        tokio::spawn(async move {
                            let _slot = slot;
                            let stopped = tx.stopped();
                            tokio::select! {
                                _=stopped=>{},
                                _=listener.forward(tx,rx)=>{}
                            }
                        });
                    }
                });
            }
        });
    }
    async fn forward(&self, mut tx: SendStream, mut rx: RecvStream) {
        match self {
            Self::Master(router, address) => {
                serve_http(tokio::io::join(rx, tx), router.clone(), Some(*address)).await;
            }
            Self::Worker(address) => {
                let Ok(Ok(Some(first))) =
                    timeout(Duration::from_secs(5), rx.read_chunk(8192)).await
                else {
                    return;
                };
                let Ok(mut tcp) = TcpStream::connect(address).await else {
                    return;
                };
                let _ = tcp.set_nodelay(true);
                use tokio::io::AsyncWriteExt;
                if tcp.write_all(&first).await.is_err() {
                    return;
                }
                let (mut read, mut write) = tcp.split();
                let upload = async {
                    tokio::io::copy(&mut rx, &mut write).await?;
                    write.shutdown().await
                };
                let download = async {
                    if tokio::io::copy(&mut read, &mut tx).await.is_ok() {
                        let _ = tx.finish();
                    } else {
                        let _ = tx.reset(2u32.into());
                    }
                };
                tokio::pin!(download);
                tokio::select! {
                    res=upload=>if res.is_ok(){download.await},
                    _=&mut download=>{}
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enrollment_backoff_is_bounded() {
        let last = tokio::time::Instant::now();
        for (failures, seconds) in [(1, 5), (2, 10), (3, 30), (4, 60), (u32::MAX, 60)] {
            let state = Admission {
                admitted_until: 0,
                last_attempt: Some(last),
                consecutive_failures: failures,
            };
            assert_eq!(state.next_attempt(), last + Duration::from_secs(seconds));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn enrollment_retries_after_gate_failure() {
        static STATE: LazyLock<AsyncMutex<Admission>> = LazyLock::new(AsyncMutex::default);
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("admission.json");
        let key = SecretKey::generate();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = gate_url(&format!("http://{}", listener.local_addr().unwrap()), true).unwrap();
        let until = now_ms() + 30 * DAY_MS;
        let gate = tokio::spawn(async move {
            for status in [StatusCode::INTERNAL_SERVER_ERROR, StatusCode::OK] {
                let (socket, _) = listener.accept().await.unwrap();
                let service = service_fn(move |req: Request<Incoming>| async move {
                    assert_eq!(req.uri().path(), "/v1/enroll");
                    req.into_body().collect().await.unwrap();
                    let body = json!({"status":"admitted","admittedUntil":until});
                    Ok::<_, Infallible>(
                        Response::builder()
                            .status(status)
                            .body(Full::new(Bytes::from(body.to_string())))
                            .unwrap(),
                    )
                });
                hyper::server::conn::http1::Builder::new()
                    .keep_alive(false)
                    .serve_connection(TokioIo::new(socket), service)
                    .await
                    .unwrap();
            }
        });

        let check = || ensure_admission(&STATE, &key, url.clone(), cache.clone());
        assert_eq!(tokio::join!(check(), check()), (false, false));
        assert!(!cache.exists());
        tokio::time::advance(Duration::from_secs(4)).await;
        assert!(!check().await);
        assert_eq!(STATE.lock().await.consecutive_failures, 1);
        tokio::time::advance(Duration::from_secs(1)).await;
        timeout(Duration::from_secs(1), gate)
            .await
            .unwrap()
            .unwrap();
        assert!(check().await);
        assert!(cache.exists());
        let state = STATE.lock().await;
        assert_eq!(state.admitted_until, until);
        assert_eq!(state.consecutive_failures, 0);
    }

    #[test]
    fn enrollment_signature_matches_gate_contract() {
        let key = SecretKey::from_bytes(&[42; 32]);
        let id = key.public().to_string();
        let issued_at = 1_789_123_456_789;
        let payload = enrollment(&key, issued_at);
        assert_eq!(payload.as_object().unwrap().len(), 4);
        assert_eq!(payload["app"], "oxe");
        assert_eq!(payload["endpointId"], id);
        assert_eq!(payload["issuedAt"], issued_at);
        let encoded = payload["signature"].as_str().unwrap();
        assert_eq!(encoded.len(), 86);
        let mut decoded = Vec::new();
        for group in encoded.as_bytes().chunks(4) {
            let mut word = 0u32;
            for (i, byte) in group.iter().enumerate() {
                let digit = match byte {
                    b'A'..=b'Z' => byte - b'A',
                    b'a'..=b'z' => byte - b'a' + 26,
                    b'0'..=b'9' => byte - b'0' + 52,
                    b'-' => 62,
                    b'_' => 63,
                    _ => panic!("invalid base64url"),
                };
                word |= u32::from(digit) << (18 - 6 * i);
            }
            decoded.extend_from_slice(&word.to_be_bytes()[1..group.len()]);
        }
        let signature = iroh::Signature::from_bytes(&decoded.try_into().unwrap());
        let message = format!("ox-relay-gate/enroll/1\noxe\n{id}\n{issued_at}");
        key.public().verify(message.as_bytes(), &signature).unwrap();
    }

    #[test]
    fn gate_and_peer_validation() {
        assert!(gate_url("http://example.org", false).is_err());
        assert!(gate_url(OX_GATE, true).is_err());
        assert!(gate_url("http://127.0.0.1@example.org", true).is_err());
        assert!(gate_url("http://[::1]:1234/", true).is_ok());
        assert_eq!(
            gate_url(OX_GATE, false).unwrap(),
            "https://gate.oxstack.eu/v1/enroll"
        );
        let id = SecretKey::generate().public();
        for scheme in ["oxe", "iroh"] {
            assert_eq!(peer(&format!("{scheme}://{id}")).unwrap(), id);
            assert!(peer(&format!("{scheme}://{}", id.to_string().to_uppercase())).is_err());
            assert!(peer(&format!("{scheme}://abcd")).is_err());
        }
    }
}
