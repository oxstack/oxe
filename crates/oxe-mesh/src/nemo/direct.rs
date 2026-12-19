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
        stream.set_nodelay(true)?;
        #[cfg(target_os = "linux")]
        if tuning.busy_poll_us > 0 {
            let _ = socket2::SockRef::from(&stream).set_busy_poll(tuning.busy_poll_us.min(100));
        }
        Self::tcp(stream, key, worker, tuning, CONNECT)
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
        // Both proofs share the short setup deadline. The ordinary Nano
        // layout handshake follows on this same sequence starting at 3.
        if worker {
            check(link.recv()? == Ack)?;
            link.send(Ack)?;
        } else {
            link.send(Ack)?;
            check(link.recv()? == Ack)?;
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
        Self::select(quic, key, worker, addr, tuning)
    }

    fn select(
        mut quic: Quic,
        key: [u8; 32],
        worker: bool,
        addr: Option<SocketAddr>,
        tuning: Lan,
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
        let peer = vote(&mut quic, ready)?;
        if ready && peer {
            let socket = if let Some(listener) = listener {
                accept(listener)
            } else {
                TcpStream::connect_timeout(&addr.unwrap(), CONNECT)
            };
            let direct = socket.and_then(|s| Self::direct(s, key, worker, tuning));
            if vote(&mut quic, direct.is_ok())? && direct.is_ok() {
                return direct;
            }
        }
        Ok(Self::new(quic, key, worker))
    }

    pub fn is_direct(&self) -> bool {
        self.direct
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
    q.0.block_on(async {
        tokio::time::timeout(CONNECT * 3, async {
            AsyncWriteExt::write_all(&mut q.1, &[u8::from(ready)]).await?;
            let value = AsyncReadExt::read_u8(&mut q.2).await?;
            check(value <= 1)?;
            Ok(value == 1)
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
            let mut link = Link::select(q, [7; 32], false, addr, Lan::default())?;
            assert_eq!(link.is_direct(), expected);
            link.handshake(false, 42, vec![20])?;
            if bench {
                measure(&mut link, "iroh")?;
            }
            link.send(Close)?;
            assert_eq!(link.recv()?, Ack);
            Ok(())
        });
        let (tx, rx) = server.accept_bi().await?;
        tokio::task::spawn_blocking(move || -> io::Result<()> {
            let mut link = Link::select(Quic(handle, tx, rx), [7; 32], true, addr, Lan::default())?;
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
