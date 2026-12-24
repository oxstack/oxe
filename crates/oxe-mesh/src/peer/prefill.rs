// SPDX-License-Identifier: MIT
//! Mesh v3 OXF2. The width flag requires exact blocks on both crossings.
//! Lossless transport alone does not certify a peer's arithmetic or KV layout.
const EXACT: u32 = 1 << 31;
use super::*;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::sync_channel,
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Shape {
    pub epoch: u64,
    pub position: u64,
    pub start: u32,
    pub end: u32,
    pub rows: u32,
    pub width: u32,
}
pub struct Chunk {
    pub shape: Shape,
    pub values: Vec<f32>,
}
impl Shape {
    fn count(self, tag: Tag) -> Result<usize> {
        let n = (self.width as usize)
            .checked_mul(self.rows as usize)
            .ok_or("shape overflow")?;
        if self.start >= self.end
            || !(1..=16).contains(&self.rows)
            || self.width == 0
            || n > (LIMIT - 32) / 516 * 128
            || self
                .position
                .checked_add(self.rows as u64)
                .is_none_or(|p| p > tag.fast_taint_pos)
        {
            return Err("invalid prefill range".into());
        }
        Ok(n)
    }
    fn encode(self, tag: Tag, x: &[f32]) -> Result<Vec<u8>> {
        if x.len() != self.count(tag)? || !x.iter().all(|v| v.is_finite()) {
            return Err("invalid activation".into());
        }
        let mut data = Vec::with_capacity(32 + 132 * x.len().div_ceil(128));
        data.extend(self.epoch.to_le_bytes());
        data.extend(self.position.to_le_bytes());
        for v in [self.start, self.end, self.rows, self.width | EXACT] {
            data.extend(v.to_le_bytes());
        }
        for block in x.chunks(128) {
            let peak = block.iter().fold(0f32, |a, v| a.max(v.abs()));
            let scale = if peak <= 127. && block.iter().all(|v| v.fract() == 0.) {
                1.
            } else {
                (peak / 127.).max(f32::MIN_POSITIVE)
            };
            let mut codes = [0; 128];
            let exact = block.iter().zip(&mut codes).all(|(&v, code)| {
                let q = (v / scale).round().clamp(-127., 127.) as i8;
                *code = q as u8;
                (scale * f32::from(q)).to_bits() == v.to_bits()
            });
            if exact {
                data.extend(scale.to_le_bytes());
                data.extend(codes);
            } else {
                // A zero scale escapes to raw IEEE words, including signed zero.
                data.extend(0u32.to_le_bytes());
                for v in block {
                    data.extend(v.to_le_bytes());
                }
            }
        }
        Ok(data)
    }
}
impl Chunk {
    fn decode(tag: Tag, data: &[u8]) -> Result<Self> {
        if data.len() < 32 {
            return Err("short chunk".into());
        }
        let u = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().unwrap());
        if u(28) & EXACT == 0 {
            return Err("mesh v3 exact prefill required".into());
        }
        let shape = Shape {
            epoch: u64::from_le_bytes(data[..8].try_into()?),
            position: u64::from_le_bytes(data[8..16].try_into()?),
            start: u(16),
            end: u(20),
            rows: u(24),
            width: u(28) & !EXACT,
        };
        let n = shape.count(tag)?;
        let mut rest = &data[32..];
        let mut values = Vec::with_capacity(n);
        while values.len() < n {
            let (word, tail) = rest.split_first_chunk::<4>().ok_or("missing scale")?;
            let scale = f32::from_le_bytes(*word);
            let count = (n - values.len()).min(128);
            if scale.to_bits() == 0 {
                let (raw, next) = tail.split_at_checked(4 * count).ok_or("short raw block")?;
                values.extend(
                    raw.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|w| f32::from_le_bytes(*w)),
                );
                rest = next;
            } else {
                let (codes, next) = tail.split_first_chunk::<128>().ok_or("short A8 block")?;
                if !scale.is_finite()
                    || scale <= 0.
                    || codes.contains(&128)
                    || codes[count..].iter().any(|&q| q != 0)
                {
                    return Err("invalid A8 block".into());
                }
                values.extend(codes[..count].iter().map(|&q| scale * (q as i8 as f32)));
                rest = next;
            }
        }
        if !rest.is_empty() || values.iter().any(|v| !v.is_finite()) {
            return Err("invalid activation payload".into());
        }
        Ok(Self { shape, values })
    }
}
pub(super) fn respond(worker: &mut impl Worker, tag: Tag, data: &[u8]) -> Result<Vec<u8>> {
    let c = Chunk::decode(tag, data)?;
    let shape = c.shape;
    let logical = Tag {
        epoch: shape.epoch,
        ..tag
    };
    let y = worker.prefill_v2(logical, c)?;
    shape.encode(logical, &y)
}

#[derive(Default, Debug)]
pub struct Traffic {
    pub bytes: usize,
    pub fp32_bytes: usize,
    pub chunks: usize,
}
pub mod cli;
pub mod quic;
enum Hop {
    Tcp(Box<Peer>),
    Quic(Box<quic::Quic>),
}
impl Hop {
    fn exchange(&mut self, tag: Tag, data: Vec<u8>) -> Result<Vec<u8>> {
        match self {
            Self::Tcp(peer) => {
                match peer.exchange_inner(Frame::PrefillV2(data), tag.session, Some(tag))? {
                    Frame::PrefilledV2(body) => Ok(body),
                    _ => Err("unexpected response".into()),
                }
            }
            Self::Quic(q) => q.exchange(tag, data),
        }
    }
}
pub struct Stream {
    peers: Vec<Hop>,
    cuts: Vec<u32>,
}
impl Stream {
    pub fn connect(
        addrs: &[SocketAddr],
        cuts: &[u32],
        secret: &[u8],
        timeout: Duration,
    ) -> Result<Self> {
        if !(1..=8).contains(&addrs.len())
            || cuts.len() != addrs.len() + 1
            || cuts.windows(2).any(|p| p[0] >= p[1])
        {
            return Err("invalid layer cuts".into());
        }
        let peers = addrs
            .iter()
            .map(|&a| Peer::new(a, secret, timeout).map(|p| Hop::Tcp(Box::new(p))))
            .collect::<Result<_>>()?;
        Ok(Self {
            peers,
            cuts: cuts.to_vec(),
        })
    }
    /// One in-flight RPC per layer range. A single buffered chunk per
    /// boundary bounds the pipeline and propagates downstream cancellation.
    pub fn run(
        self,
        tag: Tag,
        cancel: &AtomicBool,
        mut input: impl FnMut() -> Result<Option<Chunk>> + Send,
        mut consume: impl FnMut(Chunk) -> Result<()>,
    ) -> Result<Traffic> {
        let handshake = self
            .peers
            .iter()
            .filter(|h| matches!(h, Hop::Tcp(_)))
            .count()
            * 128;
        let bytes = &std::sync::atomic::AtomicUsize::new(handshake);
        std::thread::scope(|scope| {
            let (tx, mut rx) = sync_channel(1);
            scope.spawn(move || {
                while !cancel.load(Ordering::Acquire) {
                    let item = input();
                    let done = !matches!(item, Ok(Some(_)));
                    if tx.send(item).is_err() || done {
                        break;
                    }
                }
            });
            for (mut peer, pair) in self.peers.into_iter().zip(self.cuts.windows(2)) {
                let (tx, next) = sync_channel(1);
                let (start, end) = (pair[0], pair[1]);
                scope.spawn(move || {
                    let mut pos = 0;
                    while let Ok(item) = rx.recv() {
                        let result = (|| -> Result<Option<Chunk>> {
                            if cancel.load(Ordering::Acquire) {
                                return Err("cancelled".into());
                            }
                            let Some(c) = item? else { return Ok(None) };
                            let shape = Shape {
                                start,
                                end,
                                ..c.shape
                            };
                            if shape.position != pos || shape.epoch != tag.epoch {
                                return Err("unexpected chunk".into());
                            }
                            let data = shape.encode(tag, &c.values)?;
                            let sent = data.len();
                            let body = peer.exchange(tag, data)?;
                            bytes.fetch_add(
                                sent + body.len() + 2 * (HEADER + 32),
                                Ordering::Relaxed,
                            );
                            let y = Chunk::decode(tag, &body)?;
                            if y.shape != shape {
                                return Err("stale chunk".into());
                            }
                            pos += shape.rows as u64;
                            Ok(Some(y))
                        })();
                        let done = !matches!(result, Ok(Some(_)));
                        if tx.send(result).is_err() || done {
                            break;
                        }
                    }
                });
                rx = next;
            }
            let hops = self.cuts.len() - 1;
            let mut stats = Traffic {
                bytes: handshake,
                ..Default::default()
            };
            loop {
                let item = rx.recv().map_err(|_| "cancelled")??;
                if cancel.load(Ordering::Acquire) {
                    return Err("cancelled".into());
                }
                let Some(c) = item else { break };
                stats.bytes = bytes.load(Ordering::Relaxed);
                stats.fp32_bytes += 2 * hops * c.values.len() * 4;
                stats.chunks += 1;
                consume(c)?;
            }
            if stats.chunks == 0 {
                return Err("empty stream".into());
            }
            Ok(stats)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage::{Stage, D, L};
    use std::net::TcpListener;
    struct Node(Stage);
    impl Worker for Node {
        fn prefill_v2(&mut self, _: Tag, c: Chunk) -> Result<Vec<f32>> {
            if c.shape.position != self.0.pos() as u64 {
                return Err("position".into());
            }
            self.0.run(&c.values)
        }
    }
    fn tag() -> Tag {
        Tag {
            epoch: 2,
            session: 1,
            identity: BackendIdentity {
                backend: 1,
                kv_layout: 2,
                arithmetic: 3,
            },
            fast_taint_pos: 256,
        }
    }
    #[test]
    fn authenticated_loopback() -> Result<()> {
        for hops in [1, 2, 3] {
            let mut handles = vec![];
            let mut addrs = vec![];
            let mut local = vec![];
            let cuts: Vec<_> = (1..=hops + 1).collect();
            for i in 1..=hops {
                let listener = TcpListener::bind("127.0.0.1:0")?;
                addrs.push(listener.local_addr()?);
                let range = i as usize..i as usize + 1;
                local.push(Node(Stage::new(range.clone())?));
                handles.push(std::thread::spawn(move || {
                    let mut node = Node(Stage::new(range).unwrap());
                    let _ = serve(listener.accept().unwrap().0, b"loopback", &mut node);
                }));
            }
            let peers = addrs
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let stream = cli::connect(
                &["--transport".into(), "tcp".into()],
                &peers,
                &cuts,
                b"loopback",
            )?
            .stream;
            compare(stream, hops, &cuts, local)?;
            for h in handles {
                h.join().unwrap();
            }
        }
        Ok(())
    }
    fn compare(stream: Stream, hops: u32, cuts: &[u32], mut local: Vec<Node>) -> Result<()> {
        let tag = tag();
        let mut a = Stage::new(0..1)?;
        let mut b = Stage::new(0..1)?;
        let mut tail = Stage::new(hops as usize + 1..L)?;
        let mut reference = Stage::new(hops as usize + 1..L)?;
        let ids: Vec<_> = (0..128).map(|i| (i % 63) as u8).collect();
        let mut expected = vec![];
        for chunk in ids.chunks(16) {
            let mut x = b.tokens(chunk)?;
            for (pair, node) in cuts.windows(2).zip(&mut local) {
                let s = Shape {
                    epoch: 2,
                    position: node.0.pos() as u64,
                    start: pair[0],
                    end: pair[1],
                    rows: 16,
                    width: D as u32,
                };
                x = node.prefill_v2(
                    tag,
                    Chunk {
                        shape: s,
                        values: x,
                    },
                )?;
            }
            expected.push(reference.run(&x)?);
        }
        let mut input = ids.chunks(16);
        let mut expected = expected.into_iter();
        let now = Instant::now();
        let stats = stream.run(
            tag,
            &AtomicBool::new(false),
            || {
                let Some(t) = input.next() else {
                    return Ok(None);
                };
                Ok(Some(Chunk {
                    shape: Shape {
                        epoch: 2,
                        position: a.pos() as u64,
                        start: 1,
                        end: 2,
                        rows: 16,
                        width: D as u32,
                    },
                    values: a.tokens(t)?,
                }))
            },
            |c| {
                let logits = tail.run(&c.values)?;
                assert!(logits.iter().all(|x| x.is_finite()));
                assert!(logits.iter().map(|x| x.to_bits()).eq(expected
                    .next()
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())));
                Ok(())
            },
        )?;
        eprintln!("nodes={} {stats:?} elapsed={:?}", hops + 1, now.elapsed());
        assert_eq!(stats.chunks, 8);
        assert!(expected.next().is_none());
        Ok(())
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn quic_loopback() -> Result<()> {
        use crate::wire::{endpoint, Network};
        let key = iroh::SecretKey::generate();
        let pin = key.public();
        let mut servers = vec![];
        let mut peers = vec![];
        for i in 1..=3 {
            let b = endpoint(&Network::Local).await?;
            let addr = b.addr();
            let peer = format!(
                "{}@{}",
                addr.id,
                addr.ip_addrs().next().ok_or("missing address")?
            );
            let server = tokio::spawn(async move {
                let conn = b.accept().await.unwrap().await.unwrap();
                let mut node = Node(Stage::new(i..i + 1).unwrap());
                let _ = quic::serve(conn, pin, b"fixture", tag(), &mut node).await;
                node.0.pos()
            });
            servers.push(server);
            peers.push(peer);
        }
        tokio::task::spawn_blocking(move || {
            let dir = tempfile::tempdir()?;
            let file = dir.path().join("key");
            std::fs::write(&file, key.to_bytes())?;
            let args = [
                "--transport",
                "quic",
                "--bind",
                "127.0.0.1:0",
                "--key",
                file.to_str().unwrap(),
            ]
            .map(String::from);
            let links = cli::connect(&args, &peers.join(","), &[1, 2, 3, 4], b"fixture")?;
            compare(
                links.stream,
                3,
                &[1, 2, 3, 4],
                (1..=3)
                    .map(|i| Node(Stage::new(i..i + 1).unwrap()))
                    .collect(),
            )
        })
        .await??;
        for server in servers {
            assert_eq!(server.await?, 128);
        }
        Ok(())
    }
    #[test]
    fn wide_wire_and_authentication() -> Result<()> {
        struct Identity;
        impl Worker for Identity {
            fn prefill_v2(&mut self, _: Tag, c: Chunk) -> Result<Vec<f32>> {
                Ok(c.values)
            }
        }
        for (hops, secret) in [(1, "bad"), (1, "fixture"), (2, "fixture")] {
            let mut handles = vec![];
            let mut addrs = vec![];
            for _ in 0..hops {
                let listener = TcpListener::bind("127.0.0.1:0")?;
                addrs.push(listener.local_addr()?);
                handles.push(std::thread::spawn(move || {
                    let _ = serve(listener.accept().unwrap().0, b"fixture", &mut Identity);
                }));
            }
            let cuts: Vec<_> = (1..=hops + 1).collect();
            let stream = Stream::connect(&addrs, &cuts, secret.as_bytes(), Duration::from_secs(3))?;
            let mut chunks = 0..8;
            let now = Instant::now();
            let result = stream.run(
                tag(),
                &Default::default(),
                || {
                    Ok(chunks.next().map(|i| Chunk {
                        shape: Shape {
                            epoch: 2,
                            position: 16 * i,
                            start: 1,
                            end: 2,
                            rows: 16,
                            width: 256,
                        },
                        values: (0..4096).map(|v| (v % 255) as f32 - 127.).collect(),
                    }))
                },
                |c| {
                    let expected: Vec<_> = (0..4096).map(|i| (i % 255) as f32 - 127.).collect();
                    assert_eq!(c.values, expected);
                    Ok(())
                },
            );
            if secret == "bad" {
                assert!(result.is_err())
            } else {
                let stats = result?;
                eprintln!(
                    "wide nodes={} {stats:?} elapsed={:?}",
                    hops + 1,
                    now.elapsed()
                );
                assert!(stats.fp32_bytes as f64 / stats.bytes as f64 > 3.75);
            }
            for h in handles {
                h.join().unwrap();
            }
        }
        Ok(())
    }
    #[test]
    fn mixed_exact_blocks() -> Result<()> {
        let mut x = vec![1.; 128];
        x.extend([-0., f32::from_bits(1), f32::MAX, 0.1]);
        let shape = Shape {
            epoch: 2,
            position: 0,
            start: 1,
            end: 2,
            rows: 1,
            width: x.len() as u32,
        };
        let mut data = shape.encode(tag(), &x)?;
        assert_eq!(data.len(), 32 + 132 + 4 + 16);
        let y = Chunk::decode(tag(), &data)?;
        assert!(y
            .values
            .iter()
            .zip(&x)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        data.pop();
        assert!(Chunk::decode(tag(), &data).is_err());
        data[31] &= 127;
        assert!(Chunk::decode(tag(), &data).is_err());
        Ok(())
    }
    #[test]
    fn abort_each_hop_releases_all_sessions() -> Result<()> {
        struct Hybrid {
            fail: bool,
            kv: Vec<f32>,
            recurrent: f32,
        }
        impl Worker for Hybrid {
            fn prefill_v2(&mut self, _: Tag, mut c: Chunk) -> Result<Vec<f32>> {
                self.recurrent += c.values[0];
                self.kv.push(self.recurrent);
                if self.fail && c.shape.position == 2 {
                    return Err("disconnect".into());
                }
                c.values[0] = self.recurrent;
                Ok(c.values)
            }
            fn end_session(&mut self) {
                self.kv.clear();
                self.recurrent = 0.;
            }
        }
        for failed in 0..3 {
            let mut handles = vec![];
            let mut addrs = vec![];
            for hop in 0..3 {
                let listener = TcpListener::bind("127.0.0.1:0")?;
                addrs.push(listener.local_addr()?);
                handles.push(std::thread::spawn(move || {
                    let mut node = Hybrid {
                        fail: hop == failed,
                        kv: vec![],
                        recurrent: 0.,
                    };
                    let _ = serve(listener.accept().unwrap().0, b"fixture", &mut node);
                    assert!(node.kv.is_empty() && node.recurrent == 0.);
                }));
            }
            let stream =
                Stream::connect(&addrs, &[1, 2, 3, 4], b"fixture", Duration::from_secs(2))?;
            let mut rows = 0..32;
            let mut seen = vec![];
            let result = stream.run(
                tag(),
                &Default::default(),
                || {
                    Ok(rows.next().map(|position| Chunk {
                        shape: Shape {
                            epoch: 2,
                            position,
                            start: 1,
                            end: 2,
                            rows: 1,
                            width: 1,
                        },
                        values: vec![1.],
                    }))
                },
                |c| {
                    seen.push(c.values[0]);
                    Ok(())
                },
            );
            assert!(result.is_err());
            assert_eq!(seen, [1., 4.]);
            for h in handles {
                h.join().unwrap();
            }
        }
        Ok(())
    }
    #[test]
    fn cancellation_and_bounds() -> Result<()> {
        let s = Shape {
            epoch: 2,
            position: 255,
            start: 1,
            end: 2,
            rows: 2,
            width: 128,
        };
        assert!(s.encode(tag(), &[0.; 256]).is_err());
        let stream = Stream::connect(
            &["127.0.0.1:1".parse()?],
            &[1, 2],
            b"fixture",
            Duration::from_secs(1),
        )?;
        assert!(stream
            .run(tag(), &AtomicBool::new(true), || panic!(), |_| panic!())
            .is_err());
        Ok(())
    }
}
