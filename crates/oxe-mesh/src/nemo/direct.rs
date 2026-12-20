//! Opt-in transport selection over an authenticated iroh control stream.
use super::*;
use std::{
    net::{SocketAddr, TcpListener, TcpStream},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const CONNECT: Duration = Duration::from_secs(2);
const FRAME: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, Debug, Default)]
pub struct Lan {
    pub quickack: bool,
    /// Linux only. Values above 100 microseconds are capped.
    pub busy_poll_us: u32,
}

// An individual syscall timeout alone lets a trickling sender hold a
// blocking thread forever. Share the current frame deadline with BufReader.
#[derive(Clone)]
pub(super) struct Deadline(Arc<Mutex<Instant>>, Duration);
impl Deadline {
    pub(super) fn reset(&self) {
        *self.0.lock().unwrap() = Instant::now() + self.1;
    }
    fn remaining(&self) -> io::Result<Duration> {
        self.0
            .lock()
            .unwrap()
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or(io::ErrorKind::TimedOut.into())
    }
}
struct Socket(TcpStream, Deadline, #[cfg(target_os = "linux")] Lan);
impl Read for Socket {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.set_read_timeout(Some(self.1.remaining()?))?;
        let n = self.0.read(buf)?;
        #[cfg(target_os = "linux")]
        if n > 0 && self.2.quickack {
            let _ = socket2::SockRef::from(&self.0).set_tcp_quickack(true);
        }
        Ok(n)
    }
}
impl Write for Socket {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.set_write_timeout(Some(self.1.remaining()?))?;
        self.0.write(buf)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Link {
    /// Authenticate both ends before returning a persistent encrypted link.
    /// Supply a fresh control-channel session secret as for Link::new.
    pub fn direct(stream: TcpStream, key: [u8; 32], worker: bool, tuning: Lan) -> io::Result<Self> {
        Self::tuned(stream, key, worker, tuning, prefer_fast())
    }

    fn tuned(
        stream: TcpStream,
        key: [u8; 32],
        worker: bool,
        tuning: Lan,
        prefer: bool,
    ) -> io::Result<Self> {
        tune(&stream, prefer);
        let fast = prefer && stream.peer_addr().is_ok_and(link_local);
        #[cfg(target_os = "linux")]
        if tuning.busy_poll_us > 0 {
            let _ = socket2::SockRef::from(&stream).set_busy_poll(tuning.busy_poll_us.min(100));
        }
        let mut link = Self::tcp(stream, key, worker, tuning, CONNECT)?;
        link.fast_link = fast;

        Ok(link)
    }

    fn tcp(
        stream: TcpStream,
        key: [u8; 32],
        worker: bool,
        tuning: Lan,
        timeout: Duration,
    ) -> io::Result<Self> {
        stream.set_nonblocking(false)?;
        let deadline = Deadline(Arc::new(Mutex::new(Instant::now() + timeout)), FRAME);
        #[cfg(not(target_os = "linux"))]
        let _ = tuning;
        let mut link = Self::new(
            Socket(
                stream,
                deadline.clone(),
                #[cfg(target_os = "linux")]
                tuning,
            ),
            key,
            worker,
        );
        link.direct = true;
        link.establish()?;
        let start = Instant::now();
        // Both proofs share the short setup deadline. The ordinary Nano
        // layout handshake follows on this same sequence starting at 3.
        if worker {
            check(link.recv()? == Ack)?;
            link.send(Ack)?;
        } else {
            link.send(Ack)?;
            check(link.recv()? == Ack)?;
            link.rtt_us = Some(start.elapsed().as_micros() as u64);
        }
        link.deadline = Some(deadline);
        Ok(link)
    }

    /// Call on both blocking threads with a new authenticated iroh stream.
    /// Both sides must use this negotiation API. Never retry inference RPCs.
    pub fn preferred(quic: Quic, key: [u8; 32], worker: bool) -> io::Result<Self> {
        let addr = std::env::var("OXE_NEMO_LAN_ADDR")
            .ok()
            .map(|s| s.parse::<SocketAddr>().map_err(|_| InvalidData))
            .transpose()?;
        if addr.is_some_and(|a| a.ip().is_unspecified() || a.port() == 0) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let tuning = Lan {
            quickack: std::env::var("OXE_NEMO_LAN_QUICKACK").as_deref() == Ok("1"),
            busy_poll_us: std::env::var("OXE_NEMO_LAN_BUSY_POLL_US")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0),
        };
        Self::select(
            quic,
            key,
            worker,
            addr,
            tuning,
            prefer_fast().then(netdev::get_interfaces),
        )
    }

    fn select(
        mut quic: Quic,
        key: [u8; 32],
        worker: bool,
        addr: Option<SocketAddr>,
        tuning: Lan,
        interfaces: Option<Vec<netdev::Interface>>,
    ) -> io::Result<Self> {
        // The client writes first to expose the bidirectional stream.
        // A second vote prevents split transport if setup fails on one side.
        let listener = addr
            .filter(|_| worker)
            .and_then(|a| TcpListener::bind(a).ok());
        let ready = if worker {
            listener.is_some()
        } else {
            addr.is_some()
        };
        let prefer = interfaces.is_some();
        let peer = exchange(&mut quic, u8::from(ready) | (u8::from(prefer) << 1))?;
        check(peer <= 3)?;
        if let Some(interfaces) = interfaces.filter(|_| peer & 2 != 0) {
            let socket = fast_socket(&mut quic, worker, &interfaces)?;
            let direct = socket.and_then(|s| Self::tuned(s, key, worker, tuning, true).ok());
            if vote(&mut quic, direct.is_some())? {
                if let Some(mut link) = direct {
                    link.fast_link = true;
                    return Ok(link);
                }
            }
        }
        let peer = peer & 1 != 0;
        if ready && peer {
            let socket = if let Some(listener) = listener {
                accept(listener)
            } else {
                TcpStream::connect_timeout(&addr.unwrap(), CONNECT)
            };
            let direct = socket.and_then(|s| Self::tuned(s, key, worker, tuning, prefer));
            if vote(&mut quic, direct.is_ok())? && direct.is_ok() {
                return direct;
            }
        }
        Ok(Self::new(quic, key, worker))
    }

    pub fn mesh_transport_kind(&self) -> &'static str {
        if self.fast_link {
            "thunderbolt_direct"
        } else if self.direct {
            "lan_direct"
        } else {
            "relay"
        }
    }

    /// Most recent authenticated setup round trip, measured by the initiator.
    pub fn mesh_transport_rtt_us(&self) -> Option<u64> {
        self.rtt_us
    }

    pub fn is_direct(&self) -> bool {
        self.direct
    }
}

fn prefer_fast() -> bool {
    std::env::var("OXE_MESH_THUNDERBOLT_PREF").as_deref() == Ok("1")
}

fn tune(stream: &TcpStream, prefer: bool) {
    let _ = stream.set_nodelay(true);
    if prefer {
        let socket = socket2::SockRef::from(stream);
        let _ = socket.set_send_buffer_size(4 << 20);
        let _ = socket.set_recv_buffer_size(4 << 20);
    }
}

fn link_local(addr: SocketAddr) -> bool {
    match addr {
        SocketAddr::V4(a) => a.ip().is_link_local(),
        SocketAddr::V6(a) => a.ip().is_unicast_link_local() && a.scope_id() != 0,
    }
}
fn fast_interface(name: &str) -> bool {
    ["thunderbolt", "bridge", "usb"]
        .iter()
        .any(|prefix| name.starts_with(prefix))
}

const MAX_FAST: usize = 8;

fn candidates(interfaces: &[netdev::Interface]) -> Vec<SocketAddr> {
    let mut addrs = vec![];
    for iface in interfaces.iter().filter(|i| i.is_up() && !i.is_loopback()) {
        let named = fast_interface(&iface.name);
        for ip in iface.ip_addrs() {
            let mut addr = SocketAddr::new(ip, 0);
            if let SocketAddr::V6(a) = &mut addr {
                if a.ip().is_unicast_link_local() {
                    a.set_scope_id(iface.index)
                }
            }
            if (named || link_local(addr)) && !ip.is_unspecified() && !ip.is_multicast() {
                addrs.push((!named, !link_local(addr), addr));
            }
        }
    }
    addrs.sort_unstable();
    addrs.into_iter().map(|(_, _, a)| a).collect()
}

// Scope indices are host-local. Try matching on-link interfaces only,
// preferring the local Thunderbolt bridge before other scoped routes.
fn routes(addr: SocketAddr, interfaces: &[netdev::Interface]) -> Vec<SocketAddr> {
    let mut routes = vec![];
    for i in interfaces.iter().filter(|i| i.is_up() && !i.is_loopback()) {
        if i.ip_addrs_with_prefix()
            .iter()
            .any(|net| net.contains(&addr.ip()))
        {
            let mut peer = addr;
            if let SocketAddr::V6(a) = &mut peer {
                a.set_scope_id(if a.ip().is_unicast_link_local() {
                    i.index
                } else {
                    0
                });
            }
            routes.push((!fast_interface(&i.name), peer));
        }
    }
    routes.sort_unstable();
    let mut out = Vec::new();
    for (_, a) in routes {
        if !out.contains(&a) {
            out.push(a)
        }
    }
    out
}

// The authenticated control channel carries at most eight concrete endpoints.
// Queue the TCP connect before selecting a listener, so a dead path costs
// only a short connect timeout and never a full accept timeout per address.
fn fast_socket(
    q: &mut Quic,
    worker: bool,
    interfaces: &[netdev::Interface],
) -> io::Result<Option<TcpStream>> {
    if worker {
        let listeners: Vec<_> = candidates(interfaces)
            .into_iter()
            .filter_map(|a| TcpListener::bind(a).ok())
            .take(MAX_FAST)
            .collect();
        let addresses: Vec<_> = listeners
            .iter()
            .map(TcpListener::local_addr)
            .collect::<io::Result<_>>()?;
        let data = serde_json::to_vec(&addresses)?;
        let choice = q.0.block_on(async {
            tokio::time::timeout(CONNECT * 2, async {
                AsyncWriteExt::write_u16(&mut q.1, data.len() as u16).await?;
                AsyncWriteExt::write_all(&mut q.1, &data).await?;
                AsyncReadExt::read_u8(&mut q.2).await
            })
            .await
            .map_err(|_| io::ErrorKind::TimedOut)?
        })?;
        Ok(listeners
            .into_iter()
            .nth(choice as usize)
            .and_then(|l| accept(l).ok()))
    } else {
        let data = q.0.block_on(async {
            tokio::time::timeout(CONNECT, async {
                let n = AsyncReadExt::read_u16(&mut q.2).await? as usize;
                check(n <= 1024)?;
                let mut data = vec![0; n];
                AsyncReadExt::read_exact(&mut q.2, &mut data).await?;
                Ok::<_, io::Error>(data)
            })
            .await
            .map_err(|_| io::ErrorKind::TimedOut)?
        })?;
        let addresses: Vec<SocketAddr> = serde_json::from_slice(&data)?;
        check(addresses.len() <= MAX_FAST)?;
        let mut choice = u8::MAX;
        let mut socket = None;
        let deadline = Instant::now() + CONNECT;
        'outer: for (n, a) in addresses.into_iter().enumerate() {
            if a.port() == 0
                || a.ip().is_loopback()
                || a.ip().is_unspecified()
                || a.ip().is_multicast()
            {
                continue;
            }
            for peer in routes(a, interfaces) {
                let timeout = deadline
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(150));
                if timeout.is_zero() {
                    break 'outer;
                }
                if let Ok(s) = TcpStream::connect_timeout(&peer, timeout) {
                    choice = n as u8;
                    socket = Some(s);
                    break 'outer;
                }
            }
        }
        q.0.block_on(async {
            tokio::time::timeout(CONNECT, AsyncWriteExt::write_u8(&mut q.1, choice))
                .await
                .map_err(|_| io::ErrorKind::TimedOut)?
        })?;
        Ok(socket)
    }
}

fn accept(listener: TcpListener) -> io::Result<TcpStream> {
    listener.set_nonblocking(true)?;
    let start = Instant::now();
    loop {
        match listener.accept() {
            Ok((socket, _)) => return Ok(socket),
            Err(e) if e.kind() == io::ErrorKind::WouldBlock && start.elapsed() < CONNECT => {
                std::thread::sleep(Duration::from_millis(1))
            }
            Err(e) => return Err(e),
        }
    }
}

fn vote(q: &mut Quic, ready: bool) -> io::Result<bool> {
    let peer = exchange(q, u8::from(ready))?;
    check(peer <= 1)?;
    Ok(peer == 1)
}

fn exchange(q: &mut Quic, value: u8) -> io::Result<u8> {
    q.0.block_on(async {
        tokio::time::timeout(CONNECT * 3, async {
            AsyncWriteExt::write_all(&mut q.1, &[value]).await?;
            AsyncReadExt::read_u8(&mut q.2).await
        })
        .await
        .map_err(|_| io::ErrorKind::TimedOut)?
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{endpoint, Network, ALPN};

    fn pair() -> io::Result<(TcpStream, TcpStream)> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        Ok((
            TcpStream::connect_timeout(&listener.local_addr()?, CONNECT)?,
            listener.accept()?.0,
        ))
    }

    fn iface(name: &str, index: u32, ip: &str) -> netdev::Interface {
        let mut i = netdev::Interface::dummy();
        i.name = name.into();
        i.index = index;
        i.flags = 1;
        i.ipv4.push(ip.parse().unwrap());
        i
    }

    #[test]
    fn fast_candidates_and_local_scopes() {
        let wifi = iface("wlan0", 2, "192.168.1.2/24");
        let mut bridge = iface("bridge0", 9, "10.1.1.4/24");
        bridge.ipv6.push("fe80::1/64".parse().unwrap());
        let link = iface("en5", 7, "169.254.0.2/16");
        let interfaces = [wifi, link, bridge];
        let list = candidates(&interfaces);
        assert_eq!(
            list,
            ["[fe80::1%9]:0", "10.1.1.4:0", "169.254.0.2:0"]
                .map(|s| s.parse::<SocketAddr>().unwrap())
        );
        assert_eq!(
            routes("[fe80::2%42]:9000".parse().unwrap(), &interfaces),
            vec!["[fe80::2%9]:9000".parse::<SocketAddr>().unwrap()]
        );
        assert!(routes("10.2.0.1:42".parse().unwrap(), &interfaces).is_empty());
        assert!(fast_interface("usb0") && fast_interface("thunderbolt1"));
        assert!(!fast_interface("wlan0"));
    }

    #[test]
    fn socket_tuning_is_best_effort() -> io::Result<()> {
        let (a, b) = pair()?;
        tune(&a, true);
        assert!(a.nodelay()?);
        let socket = socket2::SockRef::from(&a);
        assert!(socket.send_buffer_size()? > 0 && socket.recv_buffer_size()? > 0);
        let tuning = Lan {
            quickack: true,
            busy_poll_us: 100,
        };
        let task = std::thread::spawn(move || Link::tuned(a, [9; 32], false, tuning, true));
        let _peer = Link::tuned(b, [9; 32], true, tuning, true)?;
        let link = task.join().unwrap()?;
        assert_eq!(link.mesh_transport_kind(), "lan_direct");
        assert!(link.mesh_transport_rtt_us().is_some());
        Ok(())
    }

    fn activation(n: usize) -> Frame {
        NemoLatentExpertResp(vec![1.234567; n])
    }

    // Capture the actual post-handshake record through a duplicate socket,
    // then feed it back into the established receiver.
    fn capture() -> io::Result<(Vec<u8>, Link)> {
        let (a, b) = pair()?;
        let mut tap = b.try_clone()?;
        let task = std::thread::spawn(move || Link::direct(a, [9; 32], false, Lan::default()));
        let peer = Link::direct(b, [9; 32], true, Lan::default())?;
        let mut link = task.join().unwrap()?;
        link.send(activation(2048))?;
        let mut record = vec![0; 17 + 4 + 8192 + 16];
        tap.read_exact(&mut record)?;
        Ok((record, peer))
    }

    #[test]
    fn confidential_fresh_and_ordered() -> io::Result<()> {
        let (bytes, mut peer) = capture()?;
        let (other, mut fresh) = capture()?;
        let pattern = 1.234567_f32.to_le_bytes().repeat(8);
        assert!(!bytes.windows(pattern.len()).any(|w| w == pattern));
        assert_ne!(bytes[17..8213], other[17..8213]);
        fresh.io = io::BufReader::new(Box::new(io::Cursor::new(bytes.clone())));
        assert_eq!(fresh.recv().unwrap_err().kind(), InvalidData);
        peer.io = io::BufReader::new(Box::new(io::Cursor::new(bytes.repeat(2))));
        assert_eq!(peer.recv()?, activation(2048));
        assert_eq!(peer.recv().unwrap_err().kind(), InvalidData);
        Ok(())
    }

    #[test]
    fn rejects_corruption_and_oversize() -> io::Result<()> {
        for offset in [0, 4, 5, 16, 17, 8213] {
            let (mut record, mut peer) = capture()?;
            record[offset] ^= 1;
            peer.io = io::BufReader::new(Box::new(io::Cursor::new(record)));
            assert_eq!(peer.recv().unwrap_err().kind(), InvalidData);
        }
        Ok(())
    }

    #[test]
    fn authentication_and_deadline() -> io::Result<()> {
        let (a, b) = pair()?;
        let task = std::thread::spawn(move || Link::direct(a, [1; 32], false, Lan::default()));
        assert!(Link::direct(b, [2; 32], true, Lan::default()).is_err());
        assert!(task.join().unwrap().is_err());
        let (a, b) = pair()?;
        let start = Instant::now();
        assert!(Link::tcp(a, [0; 32], true, Lan::default(), Duration::from_millis(50)).is_err());
        assert!(start.elapsed() < CONNECT);
        drop(b);
        let (a, b) = pair()?;
        drop(b);
        assert!(Link::direct(a, [0; 32], true, Lan::default()).is_err());
        Ok(())
    }

    #[test]
    fn stalled_writer_has_a_frame_deadline() -> io::Result<()> {
        let (a, b) = pair()?;
        socket2::SockRef::from(&a).set_send_buffer_size(4096)?;
        socket2::SockRef::from(&b).set_recv_buffer_size(4096)?;
        let task = std::thread::spawn(move || Link::direct(b, [8; 32], true, Lan::default()));
        let mut link = Link::direct(a, [8; 32], false, Lan::default())?;
        let _peer = task.join().unwrap()?;
        link.deadline.as_mut().unwrap().1 = Duration::from_millis(100);
        let start = Instant::now();
        let error = link.send(activation(MAX_WORDS - 1)).unwrap_err();
        assert!(matches!(
            error.kind(),
            io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
        ));
        assert!(start.elapsed() < CONNECT);
        Ok(())
    }

    async fn session(addr: Option<SocketAddr>, expected: bool, bench: bool) -> crate::Result<()> {
        let a = endpoint(&Network::Local).await?;
        let b = endpoint(&Network::Local).await?;
        let (client, server) = tokio::join!(a.connect(b.addr(), ALPN), async {
            b.accept().await.unwrap().await
        });
        let client = client?;
        let server = server?;
        let (tx, rx) = client.open_bi().await?;
        let handle = tokio::runtime::Handle::current();
        let q = Quic(handle.clone(), tx, rx);
        let task = tokio::task::spawn_blocking(move || -> io::Result<()> {
            let mut link = Link::select(
                q,
                [7; 32],
                false,
                addr,
                Lan::default(),
                (!bench).then(Vec::new),
            )?;
            assert_eq!(link.is_direct(), expected);
            link.handshake(false, 42, vec![20])?;
            assert_eq!(
                link.mesh_transport_kind(),
                if expected { "lan_direct" } else { "relay" }
            );
            assert!(link.mesh_transport_rtt_us().is_some());
            if bench {
                measure(&mut link, "iroh")?;
            }
            link.send(Close)?;
            assert_eq!(link.recv()?, Ack);
            Ok(())
        });
        let (tx, rx) = server.accept_bi().await?;
        tokio::task::spawn_blocking(move || -> io::Result<()> {
            let mut link = Link::select(
                Quic(handle, tx, rx),
                [7; 32],
                true,
                addr,
                Lan::default(),
                (!bench).then(|| vec![iface("usb0", 1, "127.0.0.1/8")]),
            )?;
            assert_eq!(link.is_direct(), expected);
            echo(&mut link)
        })
        .await??;
        task.await??;
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn selection_and_fallback() -> crate::Result<()> {
        session(None, false, false).await?;
        let occupied = TcpListener::bind("127.0.0.1:0")?;
        let addr = occupied.local_addr()?;
        session(Some(addr), false, false).await?;
        drop(occupied);
        session(Some(addr), true, false).await
    }

    fn echo(link: &mut Link) -> io::Result<()> {
        link.handshake(false, 42, vec![20])?;
        loop {
            let f = link.recv()?;
            if f == Close {
                return link.send(Ack);
            }
            link.send(f)?;
        }
    }

    fn measure(link: &mut Link, name: &str) -> io::Result<()> {
        for b in [1, 4, 16] {
            let n = b * 2048;
            let mut times = Vec::new();
            let expected = activation(n);
            for i in 0..1100 {
                let payload = activation(n);
                let start = Instant::now();
                link.send(payload)?;
                let reply = link.recv()?;
                let us = start.elapsed().as_secs_f64() * 1e6;
                assert_eq!(reply, expected);
                if i >= 100 {
                    times.push(us);
                }
            }
            times.sort_by(f64::total_cmp);
            println!(
                "| {name} | {b} | {} | {:.1} | {:.1} | {:.1} |",
                n * 4 / 1024,
                times[499],
                times[949],
                times[989]
            );
        }
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "loopback timing, run alone with --nocapture"]
    async fn lan_rtt() -> crate::Result<()> {
        for mode in [
            "HMAC TCP",
            "AEAD TCP",
            "AEAD NODELAY",
            "AEAD NODELAY QUICKACK",
        ] {
            let open = move |s, worker| match mode {
                "HMAC TCP" => Ok(Link::new(s, [1; 32], worker)),
                "AEAD TCP" => Link::tcp(s, [1; 32], worker, Lan::default(), CONNECT),
                _ => Link::direct(
                    s,
                    [1; 32],
                    worker,
                    Lan {
                        quickack: mode.ends_with("QUICKACK"),
                        busy_poll_us: 0,
                    },
                ),
            };
            let (a, b) = pair()?;
            let task = std::thread::spawn(move || echo(&mut open(b, true)?));
            let mut link = open(a, false)?;
            link.handshake(false, 42, vec![20])?;
            measure(&mut link, mode)?;
            link.send(Close)?;
            assert_eq!(link.recv()?, Ack);
            task.join().unwrap()?;
        }
        session(None, false, true).await
    }
}
