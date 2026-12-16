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
    sync::OnceLock,
};
use tempfile::NamedTempFile;
use tokio::sync::{OnceCell, Semaphore};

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

pub(super) fn peer(raw: &str) -> Result<EndpointId, String> {
    raw.strip_prefix("iroh://")
        .unwrap_or(raw)
        .parse()
        .map_err(|_| "invalid iroh endpoint ID".into())
}

#[derive(Default)]
pub(super) struct Options {
    pub listen: bool,
    pub allowed: Vec<EndpointId>,
    key: Option<PathBuf>,
    relay: Option<String>,
}
static OPTIONS: OnceLock<Options> = OnceLock::new();
static MESH: OnceCell<Mesh> = OnceCell::const_new();

pub(super) fn parse(args: &[String]) -> Result<(&'static Options, Vec<String>), String> {
    let mut opt = Options {
        key: std::env::var_os("OXE_CLUSTER_IROH_KEY").map(PathBuf::from),
        relay: std::env::var("OXE_CLUSTER_RELAY_URL").ok(),
        ..Default::default()
    };
    let mut rest = Vec::new();
    let mut flags = args.iter();
    while let Some(flag) = flags.next() {
        let mut value = || flags.next().filter(|s| !s.starts_with("--")).ok_or(HELP);
        match flag.as_str() {
            "--iroh" => opt.listen = true,
            "--iroh-key" => opt.key = Some(value()?.into()),
            "--relay-url" => opt.relay = Some(value()?.clone()),
            "--allow-peer" => opt.allowed.push(peer(value()?)?),
            _ => rest.push(flag.clone()),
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
    pub fn secret(&self) -> Result<SecretKey, String> {
        let path = match &self.key {
            Some(p) => p.clone(),
            None => directory()?.join("iroh.key"),
        };
        load_or_create_key(&path).map_err(|e| format!("iroh key: {e}"))
    }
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
    pool: Mutex<HashMap<EndpointId, Slot>>,
}
pub(super) async fn mesh() -> Result<&'static Mesh, String> {
    MESH.get_or_try_init(|| async {
        let opt = OPTIONS.get().unwrap();
        let local = cfg!(test) || std::env::var("OXE_CLUSTER_IROH_LOCAL").as_deref() == Ok("1");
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
            if let Some(url) = &opt.relay {
                if !url.starts_with("https://") {
                    return Err("expected HTTPS relay URL".into());
                }
                builder.relay_mode(RelayMode::custom([url
                    .parse()
                    .map_err(|_| "invalid relay URL")?]))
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
            .secret_key(opt.secret()?)
            .transport_config(transport)
            .address_lookup(lookup.clone());
        if opt.listen {
            builder = builder.alpns(vec![ALPN.to_vec()]);
        }
        let endpoint = builder
            .bind()
            .await
            .map_err(|e| format!("iroh bind: {e}"))?;
        if local && opt.listen {
            let bound = endpoint
                .bound_sockets()
                .into_iter()
                .next()
                .ok_or("missing iroh loopback socket")?;
            let addr = EndpointAddr::new(endpoint.id()).with_ip_addr(bound);
            remember(&cache, addr).map_err(|e| e.to_string())?;
        }
        Ok(Mesh {
            endpoint,
            lookup,
            cache,
            local,
            pool: Mutex::default(),
        })
    })
    .await
}

impl Mesh {
    pub fn id(&self) -> EndpointId {
        self.endpoint.id()
    }
    pub fn origin(&self) -> String {
        format!("iroh://{}", self.endpoint.id())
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

pub(super) fn active() -> bool {
    MESH.initialized()
}

pub(super) async fn shutdown() {
    if let Some(mesh) = MESH.get() {
        mesh.endpoint.close().await;
    }
}

pub(super) async fn open(id: EndpointId) -> Result<Stream, Failure> {
    timeout(Duration::from_secs(5), async {
        mesh().await.ok()?.open(id).await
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
