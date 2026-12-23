//! One-shot KV transfer over caller-authenticated streams. Use a fresh
//! transfer ID agreed out of band with the exact byte count. BLAKE3 checks
//! integrity only. Never treat a successful probe as peer authentication.
use futures_util::future::try_join_all;
use std::{
    io,
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
    time::Duration,
};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::sync::Notify;
use tokio::time::{timeout, timeout_at, Instant};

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
    /// Probe preferred links with assigned frames under a caller-selected
    /// bandwidth/latency budget. A zero budget uses fallback links directly.
    /// Retain the source until every ACK arrives. On failure, including loss
    /// of the final ACK after the receiver closes, retry with a fresh transfer.
    pub async fn send(self, id: u64, bytes: &[u8], probe_budget: Duration) -> io::Result<()> {
        if bytes.is_empty() {
            return Err(invalid());
        }
        let width = self.0.len();
        let frames = bytes.len().div_ceil(FRAME_BYTES);
        let probe = (!probe_budget.is_zero()
            && self.0.iter().take(frames).any(|lane| lane.direct.is_some()))
        .then(|| vec![0; FRAME_BYTES]);
        let probe = probe.as_deref();
        try_join_all(
            self.0
                .into_iter()
                .enumerate()
                .map(|(stripe, mut lane)| async move {
                    if stripe >= frames {
                        return Ok(());
                    }
                    if let (Some(link), Some(probe)) = (&mut lane.direct, probe) {
                        if exchange(link, id, PROBE, probe, probe_budget)
                            .await
                            .is_err()
                        {
                            lane.direct = None;
                        }
                    } else {
                        lane.direct = None;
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
                    let link = lane.direct.as_mut().unwrap_or(&mut lane.fallback);
                    let _ = timeout(DEADLINE, link.shutdown()).await;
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
    changed: Notify,
    aborted: AtomicBool,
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
            changed: Notify::new(),
            aborted: AtomicBool::new(false),
            inner: Mutex::new(Staging {
                out,
                seen: vec![false; remaining],
                remaining,
            }),
        })
    }
    /// Cancel every receive task and invalidate staging for this transfer.
    pub fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
        self.changed.notify_waiters();
    }

    /// Run once per stream concurrently. The enclosing session calls abort
    /// if the sender fails or the transfer is cancelled.
    pub async fn receive(&self, mut link: Link) -> io::Result<()> {
        let wait_for_abort = async {
            loop {
                let changed = self.changed.notified();
                if self.aborted.load(Ordering::Acquire) {
                    break;
                }
                changed.await;
            }
        };
        let result = tokio::select! {
            biased;
            () = wait_for_abort => return Err(io::ErrorKind::ConnectionAborted.into()),
            result = self.receive_frames(&mut link) => result,
        };
        if self.aborted.load(Ordering::Acquire) {
            return Err(io::ErrorKind::ConnectionAborted.into());
        }
        result
    }

    async fn receive_frames(&self, link: &mut Link) -> io::Result<()> {
        let mut buf = Vec::new();
        let mut probed = false;
        let mut saw_data = false;
        loop {
            // Create the notification future before checking remaining to avoid a missed wake.
            let changed = self.changed.notified();
            tokio::pin!(changed);
            if self.inner.lock().map_err(|_| invalid())?.remaining == 0 {
                break;
            }
            let mut header = [0; 8];
            let read = tokio::select! {
                biased;
                () = &mut changed => continue,
                read = link.read(&mut header[..1]) => read?,
            };
            if read == 0 {
                break;
            }
            let deadline = Instant::now() + DEADLINE;
            let frame = timeout_at(deadline, async {
                link.read_exact(&mut header[1..]).await?;
                let id = u64::from_be_bytes(header);
                if id != self.id {
                    return Err(invalid());
                }
                let index = link.read_u64().await?;
                if index == PROBE && (probed || saw_data) {
                    return Err(invalid());
                }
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
                buf.resize(FRAME_BYTES, 0);
                let data = &mut buf[..n];
                link.read_exact(data).await?;
                if checksum(id, index, data) != sum {
                    return Err(invalid());
                }
                Ok((sum, range))
            });
            let (sum, range) = tokio::select! {
                biased;
                () = &mut changed => continue,
                result = frame => result??,
            };
            if let Some((i, range)) = range {
                saw_data = true;
                let mut s = self.inner.lock().map_err(|_| invalid())?;
                let data = &buf[..range.len()];
                if s.seen[i] {
                    if s.out[range] != *data {
                        return Err(invalid());
                    }
                } else {
                    s.out[range].copy_from_slice(data);
                    s.seen[i] = true;
                    s.remaining -= 1;
                    if s.remaining == 0 {
                        self.changed.notify_waiters();
                    }
                }
            } else {
                probed = true;
            }
            // A committed frame still needs its ACK when another lane completes.
            timeout_at(deadline, async {
                link.write_all(&sum).await?;
                link.flush().await
            })
            .await??;
        }
        let _ = timeout(DEADLINE, link.shutdown()).await;
        Ok(())
    }
    /// Publish only after sender success and completion of all receive tasks.
    pub fn finish(self) -> io::Result<&'a mut [u8]> {
        if self.aborted.into_inner() {
            return Err(io::ErrorKind::ConnectionAborted.into());
        }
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
        for (fault, final_ack_lost) in [(0, false), (1, false), (2, false), (2, true)] {
            let data = vec![7; FRAME_BYTES + if final_ack_lost { 0 } else { 5 }];
            let mut out = vec![0; data.len()];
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
                group.send(7, &data, DEADLINE),
                rx.receive(server),
                rx.receive(standby),
                inject
            );
            assert_eq!(sent.is_err(), final_ack_lost);
            second.unwrap();
            assert_eq!(first.is_err(), fault == 1);
            if final_ack_lost {
                rx.abort();
                assert!(rx.finish().is_err());
            } else {
                assert_eq!(rx.finish().unwrap(), data);
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn idle_and_partial_streams_exit_on_completion() {
        let mut out = [0; 5];
        let rx = Receiver::new(7, &mut out).unwrap();
        let (mut active, server) = pair();
        let (mut idle, standby) = pair();
        let (mut partial, half_open) = pair();
        let send = async {
            tokio::time::sleep(DEADLINE + Duration::from_secs(1)).await;
            assert!(timeout(Duration::from_millis(1), idle.read(&mut [0]))
                .await
                .is_err());
            partial.write_u8(0).await.unwrap();
            tokio::task::yield_now().await;
            exchange(&mut active, 7, 0, b"frame", DEADLINE)
                .await
                .unwrap();
            assert_eq!(idle.read(&mut [0]).await.unwrap(), 0);
            assert_eq!(partial.read(&mut [0]).await.unwrap(), 0);
            // Keep the active sender open while both standby streams exit.
            assert_eq!(active.read(&mut [0]).await.unwrap(), 0);
        };
        let (direct, idle, partial, ()) = timeout(DEADLINE * 2, async {
            tokio::join!(
                rx.receive(server),
                rx.receive(standby),
                rx.receive(half_open),
                send
            )
        })
        .await
        .unwrap();
        direct.unwrap();
        idle.unwrap();
        partial.unwrap();
        assert_eq!(rx.finish().unwrap(), b"frame");
    }

    #[tokio::test(start_paused = true)]
    async fn completion_preserves_in_flight_acks() {
        let frame = vec![7; FRAME_BYTES];
        let mut out = vec![0; FRAME_BYTES + 1];
        let rx = Receiver::new(7, &mut out).unwrap();
        let (mut first, slow_ack) = tokio::io::duplex(16);
        let (mut second, server) = pair();
        let send = async {
            let sum = checksum(7, 0, &frame);
            first.write_u64(7).await.unwrap();
            first.write_u64(0).await.unwrap();
            first.write_all(&sum).await.unwrap();
            first.write_all(&frame).await.unwrap();
            assert_eq!(first.read_u8().await.unwrap(), sum[0]);
            exchange(&mut second, 7, 1, b"x", DEADLINE).await.unwrap();
            let mut rest = [0; 31];
            first.read_exact(&mut rest).await.unwrap();
            assert_eq!(rest, sum[1..]);
        };
        let (first, second, ()) = timeout(DEADLINE, async {
            tokio::join!(rx.receive(Box::new(slow_ack)), rx.receive(server), send)
        })
        .await
        .unwrap();
        first.unwrap();
        second.unwrap();
        let received = rx.finish().unwrap();
        assert_eq!(received[..FRAME_BYTES], frame);
        assert_eq!(received[FRAME_BYTES], b'x');
    }

    #[tokio::test(start_paused = true)]
    async fn abort_unblocks_stalled_streams() {
        let mut out = [0];
        let rx = Receiver::new(7, &mut out).unwrap();
        let (_open, stalled) = pair();
        let (mut partial, half_open) = pair();
        let abort = async {
            partial.write_u8(0).await.unwrap();
            tokio::task::yield_now().await;
            rx.abort();
        };
        let (idle, partial, ()) = timeout(Duration::from_secs(1), async {
            tokio::join!(rx.receive(stalled), rx.receive(half_open), abort)
        })
        .await
        .unwrap();
        for result in [idle, partial, rx.receive(pair().0).await] {
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::ConnectionAborted);
        }
        assert_eq!(
            rx.finish().unwrap_err().kind(),
            io::ErrorKind::ConnectionAborted
        );
    }

    #[tokio::test]
    async fn rejects_repeated_and_late_probes() {
        let frame = vec![0; FRAME_BYTES];
        for first in [PROBE, 0] {
            let mut out = vec![0; FRAME_BYTES + 1];
            let rx = Receiver::new(7, &mut out).unwrap();
            let (mut client, server) = pair();
            let send = async {
                exchange(&mut client, 7, first, &frame, DEADLINE)
                    .await
                    .unwrap();
                assert!(exchange(&mut client, 7, PROBE, &frame, DEADLINE)
                    .await
                    .is_err());
            };
            let (received, ()) = tokio::join!(rx.receive(server), send);
            assert_eq!(received.unwrap_err().kind(), io::ErrorKind::InvalidData);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn idle_lanes_are_not_probed_and_zero_budget_uses_fallback() {
        for budget in [Duration::ZERO, DEADLINE] {
            let mut out = [0; 5];
            let rx = Receiver::new(7, &mut out).unwrap();
            let (fallback, server) = pair();
            let (direct, mut direct_peer) = pair();
            let (unused_direct, mut unused_peer) = pair();
            let (unused_fallback, _open) = pair();
            let group = WireGroup::new(vec![
                Lane {
                    direct: budget.is_zero().then_some(direct),
                    fallback,
                },
                Lane {
                    direct: Some(unused_direct),
                    fallback: unused_fallback,
                },
            ])
            .unwrap();
            let (sent, received) = timeout(Duration::from_secs(1), async {
                tokio::join!(group.send(7, b"frame", budget), rx.receive(server))
            })
            .await
            .unwrap();
            sent.unwrap();
            received.unwrap();
            assert_eq!(direct_peer.read(&mut [0]).await.unwrap(), 0);
            assert_eq!(unused_peer.read(&mut [0]).await.unwrap(), 0);
            assert_eq!(rx.finish().unwrap(), b"frame");
        }
    }

    #[tokio::test]
    async fn wrong_transfer_id() {
        let mut out = [0];
        let rx = Receiver::new(7, &mut out).unwrap();
        let (mut client, server) = pair();
        let (sent, received) = tokio::join!(
            exchange(&mut client, 8, 0, b"x", DEADLINE),
            rx.receive(server)
        );
        assert!(sent.is_err());
        assert_eq!(received.unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert!(rx.finish().is_err());
    }

    #[tokio::test]
    async fn empty_transfer_and_too_many_lanes() {
        assert!(Receiver::new(0, &mut []).is_err());
        let lane = || Lane {
            direct: None,
            fallback: pair().0,
        };
        assert!(WireGroup::new((0..9).map(|_| lane()).collect()).is_err());
        let err = WireGroup::new(vec![lane()])
            .unwrap()
            .send(0, &[], DEADLINE)
            .await
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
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
