//! Blocking, authenticated, ordered Nano RPC. Use one stream per inference
//! session. TCP requires a private network for confidentiality. Run the QUIC
//! adapter on a blocking thread with a live multi-thread Tokio runtime.
use io::ErrorKind::InvalidData;
use ring::hmac;
use std::io::{self, Read, Write};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

pub trait Duplex: Read + Write + Send {}
impl<T: Read + Write + Send> Duplex for T {}
pub struct Quic(
    pub tokio::runtime::Handle,
    pub iroh::endpoint::SendStream,
    pub iroh::endpoint::RecvStream,
);
impl Read for Quic {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        self.0.block_on(AsyncReadExt::read(&mut self.2, b))
    }
}
impl Write for Quic {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        self.0.block_on(AsyncWriteExt::write(&mut self.1, b))
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.block_on(self.1.flush())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(u32)]
pub enum Output {
    All,
    Last,
    Greedy,
    None,
}

#[derive(Debug, PartialEq)]
pub enum Frame {
    NemoStageBoundary {
        output: Output,
        base: u32,
        split: u32,
        tokens: Vec<u32>,
        wide: Vec<f32>,
    },
    Decide {
        keep: u32,
    },
    Draft {
        base: u32,
        seed: u32,
        depth: u32,
    },
    Proposal(Vec<u32>),
    Logits(Vec<f32>),
    Winners(Vec<u32>),
    NemoLatentExpertReq {
        block: u32,
        routes: Vec<(u32, f32)>,
        latent: Vec<f32>,
    },
    NemoLatentExpertResp(Vec<f32>),
    Ack,
    Close,
}
use Frame::*;
fn check(ok: bool) -> io::Result<()> {
    if ok {
        Ok(())
    } else {
        Err(InvalidData.into())
    }
}
impl Frame {
    fn encode(&self) -> io::Result<Vec<u32>> {
        let mut v = vec![];
        match self {
            NemoStageBoundary {
                output,
                base,
                split,
                tokens,
                wide,
            } => {
                check((1..=8).contains(&tokens.len()) && wide.len() <= tokens.len() * 9216)?;
                v.extend([1, *output as u32, *base, *split, tokens.len() as u32]);
                v.extend(tokens);
                v.extend(wide.iter().map(|x| x.to_bits()));
            }
            Decide { keep } => v.extend([2, *keep]),
            Draft { base, seed, depth } => v.extend([3, *base, *seed, *depth]),
            Proposal(t) => {
                check(t.len() <= 4)?;
                v.push(4);
                v.extend(t)
            }
            Logits(x) | NemoLatentExpertResp(x) => {
                check(x.len() <= 262144)?;
                v.push(if matches!(self, Logits(_)) { 5 } else { 7 });
                v.extend(x.iter().map(|x| x.to_bits()))
            }
            NemoLatentExpertReq {
                block,
                routes,
                latent,
            } => {
                check(routes.len() <= 10 && latent.len() <= 768)?;
                v.extend([6, *block, routes.len() as u32]);
                for (id, p) in routes {
                    v.extend([*id, p.to_bits()])
                }
                v.extend(latent.iter().map(|x| x.to_bits()))
            }
            Winners(t) => {
                check((1..=8).contains(&t.len()))?;
                v.push(10);
                v.extend(t)
            }
            Ack => v.push(8),
            Close => v.push(9),
        }
        Ok(v)
    }
    fn decode(v: &[u32]) -> io::Result<Self> {
        let floats = |x: &[u32]| -> io::Result<Vec<f32>> {
            check(!x.is_empty() && x.iter().all(|&a| f32::from_bits(a).is_finite()))?;
            Ok(x.iter().copied().map(f32::from_bits).collect())
        };
        match *v {
            [1, out @ 0..=3, base, split, n, ref rest @ ..]
                if (1..40).contains(&split) && (1..=8).contains(&n) && base <= 1048576 - n =>
            {
                let n = n as usize;
                check(
                    rest.len() > n
                        && rest.len() <= n * (9216 + 1)
                        && (rest.len() - n).is_multiple_of(n * 3),
                )?;
                Ok(NemoStageBoundary {
                    output: [Output::All, Output::Last, Output::Greedy, Output::None][out as usize],
                    base,
                    split,
                    tokens: rest[..n].to_vec(),
                    wide: floats(&rest[n..])?,
                })
            }
            [2, keep @ 0..=8] => Ok(Decide { keep }),
            [3, base, seed, depth @ 0..=3] => Ok(Draft { base, seed, depth }),
            [4, ref t @ ..] if (1..=4).contains(&t.len()) => Ok(Proposal(t.to_vec())),
            [5, ref x @ ..] if x.len() <= 262144 => Ok(Logits(floats(x)?)),
            [6, block @ 0..=40, n @ 1..=10, ref rest @ ..] => {
                let k = n as usize * 2;
                check(rest.len() > k && rest.len() <= k + 768)?;
                let mut routes = vec![];
                for pair in rest[..k].as_chunks::<2>().0 {
                    let id = pair[0];
                    let p = f32::from_bits(pair[1]);
                    check(
                        id < 512
                            && (0.0..=3.16).contains(&p)
                            && !routes.iter().any(|&(i, _)| i == id),
                    )?;
                    routes.push((id, p));
                }
                Ok(NemoLatentExpertReq {
                    block,
                    routes,
                    latent: floats(&rest[k..])?,
                })
            }
            [7, ref x @ ..] if x.len() <= 10 * 768 => Ok(NemoLatentExpertResp(floats(x)?)),
            [8] => Ok(Ack),
            [9] => Ok(Close),
            [10, ref t @ ..] if (1..=8).contains(&t.len()) => Ok(Winners(t.to_vec())),
            _ => Err(InvalidData.into()),
        }
    }
}

/// Both directions share a monotonically increasing sequence. A decision
/// always refers to the sole outstanding boundary on this stream.
pub struct Link {
    io: Box<dyn Duplex>,
    key: hmac::Key,
    seq: u64,
    worker: bool,
}
impl Link {
    /// Supply a fresh secret per stream bound to the checkpoint and partition.
    /// Never reuse a session key. Drop the stream on any error.
    pub fn new(io: impl Duplex + 'static, key: [u8; 32], worker: bool) -> Self {
        Self {
            io: Box::new(io),
            key: hmac::Key::new(hmac::HMAC_SHA256, &key),
            seq: 0,
            worker,
        }
    }
    fn header(&mut self, worker: bool, n: usize) -> io::Result<Vec<u8>> {
        self.seq = self.seq.checked_add(1).ok_or(InvalidData)?;
        let mut h = b"NEM\x01".to_vec();
        h.push(worker as u8);
        h.extend(self.seq.to_le_bytes());
        h.extend((n as u32).to_le_bytes());
        Ok(h)
    }
    pub fn send(&mut self, f: Frame) -> io::Result<()> {
        let words = f.encode()?;
        let mut data = self.header(self.worker, words.len())?;
        for w in words {
            data.extend(w.to_le_bytes())
        }
        data.extend_from_slice(hmac::sign(&self.key, &data).as_ref());
        self.io.write_all(&data)?;
        self.io.flush()
    }
    pub fn recv(&mut self) -> io::Result<Frame> {
        let mut h = [0; 17];
        self.io.read_exact(&mut h)?;
        let n = u32::from_le_bytes(h[13..].try_into().unwrap()) as usize;
        check((1..=262145).contains(&n) && self.header(!self.worker, n)? == h)?;
        let mut data = h.to_vec();
        data.resize(17 + 4 * n, 0);
        self.io.read_exact(&mut data[17..])?;
        let mut tag = [0; 32];
        self.io.read_exact(&mut tag)?;
        hmac::verify(&self.key, &data, &tag).map_err(|_| InvalidData)?;
        Frame::decode(
            &data[17..]
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect::<Vec<_>>(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::Cursor, os::unix::net::UnixStream};
    #[test]
    fn authenticated_sizes_and_rejection() -> io::Result<()> {
        let (tx, mut rx) = UnixStream::pair()?;
        let mut link = Link::new(tx, [1; 32], false);
        let req = NemoLatentExpertReq {
            block: 17,
            routes: vec![(511, 0.5)],
            latent: vec![-0.; 768],
        };
        let stage = NemoStageBoundary {
            output: Output::All,
            base: 65536,
            split: 20,
            tokens: vec![2],
            wide: vec![1.; 9216],
        };
        assert_eq!(stage.encode()?.len() * 4, 36864 + 24);
        assert_eq!(req.encode()?.len() * 4, 3072 + 20);
        link.send(req)?;
        drop(link);
        let mut bytes = vec![];
        rx.read_to_end(&mut bytes)?;
        let reader = |b: Vec<u8>| Link::new(Cursor::new(b), [1; 32], true);
        let mut repeated = reader(bytes.repeat(2));
        assert!(matches!(repeated.recv()?, NemoLatentExpertReq { .. }));
        assert!(repeated.recv().is_err());
        for i in [0, 3, 4, 5, 13, 17, 42, bytes.len() - 1] {
            assert!(reader(bytes[..i].to_vec()).recv().is_err());
            let mut bad = bytes.clone();
            bad[i] ^= 1;
            assert!(reader(bad).recv().is_err());
        }
        bytes[13..17].fill(255);
        assert_eq!(reader(bytes).recv().unwrap_err().kind(), InvalidData);
        for bad in [
            &[2, 9][..],
            &[1, 0, 20, 9],
            &[1, 0, 20, 1, 1, 1],
            &[6, 41, 1, 2, 0, 0],
            &[6, 1, 2, 1, 0, 1, 0, 0],
            &[7, f32::NAN.to_bits()],
        ] {
            assert!(Frame::decode(bad).is_err())
        }
        Ok(())
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn quic_round_trip() -> crate::Result<()> {
        use crate::wire::{endpoint, Network, ALPN};
        let a = endpoint(&Network::Local).await?;
        let b = endpoint(&Network::Local).await?;
        let (client, server) = tokio::join!(a.connect(b.addr(), ALPN), async {
            b.accept().await.unwrap().await
        });
        let client = client?;
        let server = server?;
        let (tx, rx) = client.open_bi().await?;
        let handle = tokio::runtime::Handle::current();
        let mut link = Link::new(Quic(handle.clone(), tx, rx), [2; 32], false);
        let task = tokio::task::spawn_blocking(move || -> io::Result<()> {
            link.send(Close)?;
            assert_eq!(link.recv()?, Ack);
            Ok(())
        });
        let (tx, rx) = server.accept_bi().await?;
        tokio::task::spawn_blocking(move || -> io::Result<()> {
            let mut peer = Link::new(Quic(handle, tx, rx), [2; 32], true);
            assert_eq!(peer.recv()?, Close);
            peer.send(Ack)
        })
        .await??;
        task.await??;
        Ok(())
    }
}
