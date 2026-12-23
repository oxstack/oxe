//! One-shot KV transfer over caller-authenticated streams. Use a fresh
//! transfer ID agreed out of band with the exact byte count. BLAKE3 checks
//! integrity only. Never treat a successful probe as peer authentication.
use futures_util::future::try_join_all;
use std::{io, sync::Mutex, time::Duration};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::time::timeout;

pub const FRAME_BYTES: usize = 256 * 1024;
const PROBE: u64 = u64::MAX;
const DEADLINE: Duration = Duration::from_secs(10);
pub trait Stream: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> Stream for T {}
pub type Link = Box<dyn Stream>;
/// Supply a stream routed over the preferred interface (e.g. USB4) and
/// a TCP or joined iroh stream as backup. Only one is active per stripe.
pub struct Lane {
    pub direct: Option<Link>,
    pub fallback: Link,
}
pub struct WireGroup(Vec<Lane>);

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid KV frame or transfer")
}
fn checksum(id: u64, index: u64, data: &[u8]) -> [u8; 32] {
    *blake3::Hasher::new()
        .update(&id.to_be_bytes())
        .update(&index.to_be_bytes())
        .update(data)
        .finalize()
        .as_bytes()
}
async fn exchange(
    stream: &mut Link,
    id: u64,
    index: u64,
    data: &[u8],
    deadline: Duration,
) -> io::Result<()> {
    timeout(deadline, async {
        let sum = checksum(id, index, data);
        stream.write_u64(id).await?;
        stream.write_u64(index).await?;
        stream.write_all(&sum).await?;
        stream.write_all(data).await?;
        stream.flush().await?;
        let mut ack = [0; 32];
        stream.read_exact(&mut ack).await?;
        if ack != sum {
            return Err(invalid());
        }
        Ok(())
    })
    .await?
}
impl WireGroup {
    pub fn new(lanes: Vec<Lane>) -> io::Result<Self> {
        if !(1..=8).contains(&lanes.len()) {
            return Err(invalid());
        }
        Ok(Self(lanes))
    }
    /// Probe every preferred link with a full frame under a caller-selected
    /// bandwidth/latency budget. Retain the source until every ACK arrives.
    /// On total transport failure discard the incomplete receiver and retry
    /// with a fresh transfer. Never publish partial state.
    pub async fn send(self, id: u64, bytes: &[u8], probe_budget: Duration) -> io::Result<()> {
        if bytes.is_empty() {
            return Err(invalid());
        }
        let width = self.0.len();
        let probe = vec![0; FRAME_BYTES];
        let probe = &probe;
        try_join_all(
            self.0
                .into_iter()
                .enumerate()
                .map(|(stripe, mut lane)| async move {
                    if let Some(link) = &mut lane.direct {
                        if exchange(link, id, PROBE, probe, probe_budget)
                            .await
                            .is_err()
                        {
                            lane.direct = None;
                        }
                    }
                    for (index, data) in bytes
                        .chunks(FRAME_BYTES)
                        .enumerate()
                        .skip(stripe)
                        .step_by(width)
                    {
                        if let Some(link) = &mut lane.direct {
                            if exchange(link, id, index as u64, data, DEADLINE)
                                .await
                                .is_ok()
                            {
                                continue;
                            }
                            lane.direct = None;
                        }
                        exchange(&mut lane.fallback, id, index as u64, data, DEADLINE).await?;
                    }
                    Ok::<_, io::Error>(())
                }),
        )
        .await?;
        Ok(())
    }
}

/// Shared across the receiver tasks for a transfer. The caller supplies
/// budgeted staging storage. No peer-controlled length drives allocation.
pub struct Receiver<'a> {
    id: u64,
    len: usize,
    inner: Mutex<Staging<'a>>,
}
struct Staging<'a> {
    out: &'a mut [u8],
    seen: Vec<bool>,
    remaining: usize,
}
impl<'a> Receiver<'a> {
    pub fn new(id: u64, out: &'a mut [u8]) -> io::Result<Self> {
        if out.is_empty() {
            return Err(invalid());
        }
        let len = out.len();
        let remaining = len.div_ceil(FRAME_BYTES);
        Ok(Self {
            id,
            len,
            inner: Mutex::new(Staging {
                out,
                seen: vec![false; remaining],
                remaining,
            }),
        })
    }
    /// Run once per stream concurrently, within the enclosing session's
    /// lifetime. A failed direct stream does not invalidate other streams.
    pub async fn receive(&self, mut link: Link) -> io::Result<()> {
        let mut buf = vec![0; FRAME_BYTES];
        loop {
            let mut header = [0; 8];
            if link.read(&mut header[..1]).await? == 0 {
                return Ok(());
            }
            timeout(DEADLINE, async {
                link.read_exact(&mut header[1..]).await?;
                let id = u64::from_be_bytes(header);
                if id != self.id {
                    return Err(invalid());
                }
                let index = link.read_u64().await?;
                let mut sum = [0; 32];
                link.read_exact(&mut sum).await?;
                let range = if index == PROBE {
                    None
                } else {
                    let i = usize::try_from(index).map_err(|_| invalid())?;
                    let start = i
                        .checked_mul(FRAME_BYTES)
                        .filter(|s| *s < self.len)
                        .ok_or_else(invalid)?;
                    Some((i, start..start.saturating_add(FRAME_BYTES).min(self.len)))
                };
                let n = range.as_ref().map_or(FRAME_BYTES, |(_, r)| r.len());
                let data = &mut buf[..n];
                link.read_exact(data).await?;
                if checksum(id, index, data) != sum {
                    return Err(invalid());
                }
                if let Some((i, range)) = range {
                    let mut s = self.inner.lock().map_err(|_| invalid())?;
                    if s.seen[i] {
                        if s.out[range] != *data {
                            return Err(invalid());
                        }
                    } else {
                        s.out[range].copy_from_slice(data);
                        s.seen[i] = true;
                        s.remaining -= 1;
                    }
                }
                link.write_all(&sum).await?;
                link.flush().await?;
                Ok::<_, io::Error>(())
            })
            .await??;
        }
    }
    /// Publish only after sender success and completion of all receive tasks.
    pub fn finish(self) -> io::Result<&'a mut [u8]> {
        let s = self.inner.into_inner().map_err(|_| invalid())?;
        if s.remaining != 0 {
            return Err(invalid());
        }
        Ok(s.out)
    }
}

/// The old epoch serves requests throughout warmup. A new epoch cannot
/// accept traffic until prefill then decode are ready, in that order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Serving,
    Prefilling(u64),
    StartingDecode(u64),
    Draining(u64),
}
pub struct Reload {
    active: u64,
    latest: u64,
    phase: Phase,
}
impl Reload {
    pub fn new(active: u64) -> Self {
        Self {
            active,
            latest: active,
            phase: Phase::Serving,
        }
    }
    pub fn active(&self) -> u64 {
        self.active
    }
    pub fn phase(&self) -> Phase {
        self.phase
    }
    pub fn begin(&mut self, epoch: u64) -> bool {
        if self.phase != Phase::Serving || epoch <= self.latest {
            return false;
        }
        self.latest = epoch;
        self.phase = Phase::Prefilling(epoch);
        true
    }
    pub fn prefill_ready(&mut self, epoch: u64) -> bool {
        if self.phase != Phase::Prefilling(epoch) {
            return false;
        }
        self.phase = Phase::StartingDecode(epoch);
        true
    }
    pub fn decode_ready(&mut self, epoch: u64) -> bool {
        if self.phase != Phase::StartingDecode(epoch) {
            return false;
        }
        self.phase = Phase::Draining(self.active);
        self.active = epoch;
        true
    }
    pub fn abort(&mut self, epoch: u64) -> bool {
        if self.phase != Phase::Prefilling(epoch) && self.phase != Phase::StartingDecode(epoch) {
            return false;
        }
        self.phase = Phase::Serving;
        true
    }
    /// Retire the previous epoch only after its last outstanding request.
    pub fn drained(&mut self, epoch: u64, in_flight: usize) -> bool {
        if self.phase != Phase::Draining(epoch) || in_flight != 0 {
            return false;
        }
        self.phase = Phase::Serving;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pair() -> (Link, Link) {
        let (a, b) = tokio::io::duplex(4096);
        (Box::new(a), Box::new(b))
    }
    #[tokio::test]
    async fn striped_tcp() {
        let data: Vec<_> = (0..FRAME_BYTES * 9 + 37).map(|i| (i % 251) as u8).collect();
        let mut out = vec![0; data.len()];
        let rx = Receiver::new(1, &mut out).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut lanes = vec![];
        let mut tasks = vec![];
        for _ in 0..8 {
            let client = tokio::net::TcpStream::connect(listener.local_addr().unwrap())
                .await
                .unwrap();
            let (server, _) = listener.accept().await.unwrap();
            let (backup, closed) = pair();
            drop(closed);
            lanes.push(Lane {
                direct: Some(Box::new(client)),
                fallback: backup,
            });
            tasks.push(rx.receive(Box::new(server)));
        }
        let (sent, received) = tokio::join!(
            WireGroup::new(lanes).unwrap().send(1, &data, DEADLINE),
            try_join_all(tasks)
        );
        sent.unwrap();
        received.unwrap();
        assert_eq!(rx.finish().unwrap(), data);
    }
    #[tokio::test]
    async fn retry() {
        for fault in 0..3 {
            let data = b"frame";
            let mut out = [0; 5];
            let rx = Receiver::new(7, &mut out).unwrap();
            let (direct, mut proxy_in) = pair();
            let (mut proxy_out, server) = pair();
            let (backup, standby) = pair();
            let group = WireGroup::new(vec![Lane {
                direct: Some(direct),
                fallback: backup,
            }])
            .unwrap();
            let inject = async move {
                if fault == 0 {
                    return;
                } // unavailable at probe
                let mut packet = vec![0; 48 + FRAME_BYTES];
                proxy_in.read_exact(&mut packet).await.unwrap();
                proxy_out.write_all(&packet).await.unwrap();
                let mut ack = [0; 32];
                proxy_out.read_exact(&mut ack).await.unwrap();
                proxy_in.write_all(&ack).await.unwrap();
                packet.truncate(48 + data.len());
                proxy_in.read_exact(&mut packet).await.unwrap();
                if fault == 1 {
                    packet[48] ^= 1;
                }
                proxy_out.write_all(&packet).await.unwrap();
                if fault == 2 {
                    proxy_out.read_exact(&mut ack).await.unwrap();
                } // lose ACK
            };
            let (sent, first, second, ()) = tokio::join!(
                group.send(7, data, DEADLINE),
                rx.receive(server),
                rx.receive(standby),
                inject
            );
            sent.unwrap();
            second.unwrap();
            assert_eq!(first.is_err(), fault == 1);
            assert_eq!(rx.finish().unwrap(), data);
        }
    }
    #[tokio::test]
    async fn incomplete() {
        let mut buf = [0; 1];
        assert!(Receiver::new(0, &mut buf).unwrap().finish().is_err());
        assert!(WireGroup::new(vec![]).is_err());
        let (fallback, _) = pair();
        assert!(WireGroup::new(vec![Lane {
            direct: None,
            fallback
        }])
        .unwrap()
        .send(0, b"x", DEADLINE)
        .await
        .is_err());
    }
    #[test]
    fn reload_order() {
        let mut r = Reload::new(2);
        assert!(r.begin(3));
        assert!(!r.decode_ready(3));
        assert!(r.abort(3));
        assert!(!r.begin(3));
        assert!(r.begin(4));
        assert!(!r.prefill_ready(3));
        assert!(r.prefill_ready(4));
        assert_eq!(r.active(), 2);
        assert!(!r.decode_ready(3));
        assert!(r.decode_ready(4));
        assert_eq!(r.active(), 4);
        assert!(!r.begin(5));
        assert!(!r.drained(2, 1));
        assert!(r.drained(2, 0));
        assert!(r.begin(5));
    }
}
