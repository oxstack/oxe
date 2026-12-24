//! Ordered, authenticated OXF1 request/response streams for trusted networks.
//! MACs authenticate both endpoints and both directions. Payloads are plaintext.
use crate::{fleet::*, Result};
use ring::{
    hmac,
    rand::{SecureRandom, SystemRandom},
};
use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    time::{Duration, Instant},
};
const LIMIT: usize = 4 * 1024 * 1024;
const HEADER: usize = 57;
const IDLE: Duration = Duration::from_secs(30);
pub type DraftRequest = MeshDraftRequest;
pub type DraftBatch = MeshDraftTree;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Format {
    Fp16 = 1,
    Bf16 = 2,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSlab {
    pub format: Format,
    pub words: Vec<u16>,
}
impl TensorSlab {
    fn encode(&self) -> Result<Vec<u8>> {
        if self.words.is_empty() || self.words.len() > LIMIT / 2 {
            return Err("invalid slab length".into());
        }
        let mut bytes = Vec::with_capacity(self.words.len() * 2 + 1);
        bytes.push(self.format as u8);
        for v in &self.words {
            bytes.extend(v.to_le_bytes())
        }
        Ok(bytes)
    }
    pub(crate) fn decode(b: &[u8]) -> Result<Self> {
        if b.len() < 3 || b.len() > LIMIT + 1 || b.len().is_multiple_of(2) {
            return Err("invalid slab".into());
        }
        let format = match b[0] {
            1 => Format::Fp16,
            2 => Format::Bf16,
            _ => return Err("invalid precision".into()),
        };
        let words = b[1..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| u16::from_le_bytes(*v))
            .collect();
        let s = Self { format, words };
        if !s.values().all(f32::is_finite) {
            return Err("nonfinite slab".into());
        }
        Ok(s)
    }
    pub fn values(&self) -> impl Iterator<Item = f32> + '_ {
        self.words.iter().map(|&v| match self.format {
            Format::Fp16 => half::f16::from_bits(v).to_f32(),
            Format::Bf16 => half::bf16::from_bits(v).to_f32(),
        })
    }
}
fn key(secret: &[u8]) -> Result<hmac::Key> {
    if secret.is_empty() {
        return Err("mesh secret required".into());
    }
    Ok(hmac::Key::new(hmac::HMAC_SHA256, secret))
}
fn remaining(end: Instant) -> Result<Duration> {
    end.checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
        .ok_or_else(|| "mesh deadline".into())
}
fn read(s: &mut TcpStream, mut b: &mut [u8], end: Instant) -> Result<()> {
    while !b.is_empty() {
        s.set_read_timeout(Some(remaining(end)?))?;
        match s.read(b) {
            Ok(0) => return Err("peer closed".into()),
            Ok(n) => b = &mut b[n..],
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}
fn write(s: &mut TcpStream, mut b: &[u8], end: Instant) -> Result<()> {
    while !b.is_empty() {
        s.set_write_timeout(Some(remaining(end)?))?;
        match s.write(b) {
            Ok(0) => return Err("peer closed".into()),
            Ok(n) => b = &b[n..],
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}
struct Link {
    io: TcpStream,
    key: hmac::Key,
    seq: u64,
}
impl Link {
    fn new(mut io: TcpStream, root: &hmac::Key, client: bool, end: Instant) -> Result<Self> {
        io.set_nodelay(true)?;
        let mut challenge = [0; 64];
        let (first, last) = challenge.split_at_mut(32);
        let rng = SystemRandom::new();
        if client {
            rng.fill(first).map_err(|_| "nonce")?;
            write(&mut io, first, end)?;
            read(&mut io, last, end)?;
        } else {
            read(&mut io, first, end)?;
            rng.fill(last).map_err(|_| "nonce")?;
            write(&mut io, last, end)?;
        }
        let session = hmac::sign(root, &challenge);
        let key = key(session.as_ref())?;
        if client {
            let mut proof = [0; 32];
            read(&mut io, &mut proof, end)?;
            hmac::verify(&key, b"OXF1 worker", &proof).map_err(|_| "authentication failed")?;
            write(&mut io, hmac::sign(&key, b"OXF1 client").as_ref(), end)?;
        } else {
            write(&mut io, hmac::sign(&key, b"OXF1 worker").as_ref(), end)?;
            let mut proof = [0; 32];
            read(&mut io, &mut proof, end)?;
            hmac::verify(&key, b"OXF1 client", &proof).map_err(|_| "authentication failed")?;
        }
        Ok(Self { io, key, seq: 0 })
    }
    fn send(&mut self, f: Frame, tag: Tag, end: Instant) -> Result<()> {
        let mut bytes = f.encode(tag);
        if bytes.len() > LIMIT + 128 {
            return Err("oversized frame".into());
        }
        let sig = hmac::sign(&self.key, &bytes);
        bytes.extend(sig.as_ref());
        write(&mut self.io, &bytes, end)
    }
    fn receive(&mut self, client: bool, end: Instant) -> Result<(Tag, Frame)> {
        let mut header = [0; HEADER];
        read(&mut self.io, &mut header, end)?;
        let size = u32::from_le_bytes(header[5..9].try_into()?) as usize;
        let cap = match (client, header[4]) {
            (false, 9) | (true, 10) => LIMIT,
            (false, 7) | (true, 8) => LIMIT + 25,
            (false, 1) => 12 + 4096 * 4,
            (true, 2) => 64 * 8,
            (false, 4) | (true, 5) => LIMIT + 14,
            _ => return Err("unexpected frame".into()),
        };
        let magic = if matches!(header[4], 9 | 10) {
            b"OXF2"
        } else {
            b"OXF1"
        };
        if &header[..4] != magic || size > cap {
            return Err("frame rejected".into());
        }
        let mut buf = Vec::with_capacity(HEADER + size + 32);
        buf.extend(header);
        buf.resize(HEADER + size + 32, 0);
        read(&mut self.io, &mut buf[HEADER..], end)?;
        let (data, signature) = buf.split_at(HEADER + size);
        hmac::verify(&self.key, data, signature).map_err(|_| "authentication failed")?;
        let word = |i: usize| u64::from_le_bytes(header[i..i + 8].try_into().unwrap());
        let tag = Tag {
            session: word(9),
            epoch: word(17),
            identity: BackendIdentity {
                backend: word(25),
                kv_layout: word(33),
                arithmetic: word(41),
            },
            fast_taint_pos: word(49),
        };
        if tag.epoch != self.seq {
            return Err("stale sequence".into());
        }
        Ok((tag, Frame::decode(header[4], &data[HEADER..])?))
    }
}
fn validate(q: &DraftRequest) -> Result<()> {
    if q.position != q.suffix.len() as u64
        || !(1..=4096).contains(&q.position)
        || !(1..=64).contains(&q.budget)
    {
        return Err("full verified prefix required".into());
    }
    Ok(())
}
pub fn prefix_hash(prefix: &[u32]) -> u64 {
    let mut h = blake3::Hasher::new();
    for t in prefix {
        h.update(&t.to_le_bytes());
    }
    u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap())
}
fn valid_batch(b: &DraftBatch, budget: u32) -> bool {
    !b.nodes.is_empty()
        && b.nodes.len() <= budget as usize
        && b.nodes
            .iter()
            .enumerate()
            .all(|(i, n)| n.parent as usize <= i)
}
mod pipeline;
pub mod prefill;
pub use pipeline::*;
/// No state from a partial pipeline may survive the connection that owns it.
struct Session<'a, W: Worker>(&'a mut W);
impl<W: Worker> Drop for Session<'_, W> {
    fn drop(&mut self) {
        self.0.end_session();
    }
}
pub trait Worker {
    /// Release tentative attention and recurrent state even on cancellation.
    fn end_session(&mut self) {}
    fn prefill_v2(&mut self, _: Tag, _: prefill::Chunk) -> Result<Vec<f32>> {
        Err("prefill v2 unavailable".into())
    }
    /// Invoked once per connection strictly after mutual HMAC authentication succeeds.
    fn on_authenticated(&mut self) -> Result<()> {
        Ok(())
    }

    /// The worker must match the complete logical tag and shard before execution.
    fn forward(&mut self, _: Tag, _: &HiddenSlab) -> Result<TensorSlab> {
        Err("shard unavailable".into())
    }

    fn draft(&mut self, _: &DraftRequest) -> Result<DraftBatch> {
        Err("draft unavailable".into())
    }
    fn negative(&mut self, _: u32, _: u64, _: TensorSlab) -> Result<TensorSlab> {
        Err("CFG unavailable".into())
    }
}
const HANDSHAKE: Duration = Duration::from_secs(2);
const BACKOFF: Duration = Duration::from_secs(5);

pub fn serve(io: TcpStream, secret: &[u8], worker: &mut impl Worker) -> Result<()> {
    let mut link = Link::new(io, &key(secret)?, false, Instant::now() + HANDSHAKE)?;
    let session = Session(worker);
    let worker = &mut *session.0;
    worker.on_authenticated()?;
    loop {
        link.seq = link.seq.checked_add(1).ok_or("sequence exhausted")?;
        let (tag, msg) = link.receive(false, Instant::now() + IDLE)?;
        let reply = match msg {
            Frame::PrefillV2(data) => Frame::PrefilledV2(prefill::respond(worker, tag, &data)?),
            Frame::Forward(mut s) => {
                let logical = Tag {
                    epoch: s.epoch,
                    ..tag
                };
                s.validate(logical)?;
                let result = worker.forward(logical, &s)?;
                s.check_result(&result)?;
                s.hidden = result;
                Frame::Forwarded(s)
            }
            Frame::Draft(q) => {
                validate(&q)?;
                if tag.session != prefix_hash(&q.suffix) {
                    return Err("stale prefix".into());
                }
                let b = worker.draft(&q)?;
                if !valid_batch(&b, q.budget) {
                    return Err("invalid batch".into());
                }
                Frame::Tree(b)
            }
            Frame::Split(q) if q.branch == Branch::Unconditional => {
                let x = TensorSlab::decode(&q.latent)?;
                let y = worker.negative(q.step, q.conditioning, x)?;
                Frame::Latent(MeshCfgLatentResponse {
                    step: q.step,
                    branch: q.branch,
                    prediction: y.encode()?,
                })
            }
            _ => return Err("unsupported request".into()),
        };
        link.send(reply, tag, Instant::now() + IDLE)?;
    }
}
struct Peer {
    addr: SocketAddr,
    secret: hmac::Key,
    timeout: Duration,
    link: Option<Link>,
    backoff_until: Option<Instant>,
}
impl Peer {
    fn new(addr: SocketAddr, secret: &[u8], timeout: Duration) -> Result<Self> {
        if timeout.is_zero() || timeout > IDLE {
            return Err("invalid timeout".into());
        }
        Ok(Self {
            addr,
            secret: key(secret)?,
            timeout,
            link: None,
            backoff_until: None,
        })
    }
    fn exchange(&mut self, frame: Frame, hash: u64) -> Result<Frame> {
        if let Some(until) = self.backoff_until {
            if Instant::now() < until {
                return Err("mesh peer in cooldown".into());
            }
            self.backoff_until = None;
        }
        let res = self.exchange_inner(frame, hash, None);
        if res.is_err() {
            self.backoff_until = Some(Instant::now() + BACKOFF);
        }
        res
    }
    fn exchange_inner(&mut self, frame: Frame, hash: u64, logical: Option<Tag>) -> Result<Frame> {
        let end = Instant::now() + self.timeout;
        let mut link = match self.link.take() {
            Some(s) => s,
            None => Link::new(
                TcpStream::connect_timeout(&self.addr, self.timeout)?,
                &self.secret,
                true,
                end,
            )?,
        };
        link.seq = link.seq.checked_add(1).ok_or("sequence exhausted")?;
        let tag = Tag {
            session: hash,
            epoch: link.seq,
            identity: BackendIdentity {
                backend: 0,
                kv_layout: 0,
                arithmetic: 0,
            },
            fast_taint_pos: u64::MAX,
        };
        let tag = logical.map_or(tag, |t| Tag {
            epoch: link.seq,
            ..t
        });
        link.send(frame, tag, end)?;
        let (echo, reply) = link.receive(true, end)?;
        if echo != tag {
            return Err("stale reply".into());
        }
        self.link = Some(link);
        Ok(reply)
    }
}
pub struct MeshDraftPeer(Peer);
pub struct MeshCfgPeer(Peer);
impl MeshDraftPeer {
    pub fn new(addr: SocketAddr, secret: &[u8], timeout: Duration) -> Result<Self> {
        Ok(Self(Peer::new(addr, secret, timeout)?))
    }
    /// Returns untrusted proposals. The target must independently verify every token.
    pub fn propose(&mut self, q: &DraftRequest, verified_hash: u64) -> Result<DraftBatch> {
        validate(q)?;
        if prefix_hash(&q.suffix) != verified_hash {
            return Err("stale draft prefix".into());
        }
        match self.0.exchange(Frame::Draft(q.clone()), verified_hash)? {
            Frame::Tree(b) if valid_batch(&b, q.budget) => Ok(b),
            _ => Err("invalid draft".into()),
        }
    }
}
impl MeshCfgPeer {
    pub fn new(addr: SocketAddr, secret: &[u8], timeout: Duration) -> Result<Self> {
        Ok(Self(Peer::new(addr, secret, timeout)?))
    }
    fn negative(&mut self, step: u32, id: u64, x: &TensorSlab) -> Result<TensorSlab> {
        let q = MeshCfgSplitRequest {
            step,
            branch: Branch::Unconditional,
            conditioning: id,
            latent: x.encode()?,
        };
        match self.0.exchange(Frame::Split(q), id)? {
            Frame::Latent(r) if r.step == step && r.branch == Branch::Unconditional => {
                let y = TensorSlab::decode(&r.prediction)?;
                if y.format != x.format || y.words.len() != x.words.len() {
                    return Err("incompatible prediction".into());
                }
                Ok(y)
            }
            _ => Err("invalid CFG response".into()),
        }
    }
}
/// Both local callbacks use the same precision and shape as the remote model.
/// Returns the merged prediction and whether the peer supplied the negative pass.
pub fn cfg(
    peer: Option<&mut MeshCfgPeer>,
    step: u32,
    id: u64,
    x: &TensorSlab,
    guidance: f32,
    positive: impl FnOnce() -> TensorSlab,
    negative: impl FnOnce() -> TensorSlab,
) -> Result<(Vec<f32>, bool)> {
    try_cfg(
        peer,
        step,
        id,
        x,
        guidance,
        || Ok(positive()),
        || Ok(negative()),
    )
}
/// Fallible model calls preserve backend errors through both paths.
pub fn try_cfg(
    peer: Option<&mut MeshCfgPeer>,
    step: u32,
    id: u64,
    x: &TensorSlab,
    guidance: f32,
    positive: impl FnOnce() -> Result<TensorSlab>,
    negative: impl FnOnce() -> Result<TensorSlab>,
) -> Result<(Vec<f32>, bool)> {
    if !guidance.is_finite() {
        return Err("nonfinite guidance".into());
    }
    let (cond, remote) = if let Some(p) = peer {
        std::thread::scope(|s| {
            let h = s.spawn(|| p.negative(step, id, x));
            let pos = positive();
            let rem = match h.join() {
                Ok(Ok(slab)) => Some(slab),
                Ok(Err(e)) => {
                    eprintln!("mesh cfg fallback (remote error: {e})");
                    None
                }
                Err(_) => {
                    eprintln!("mesh cfg fallback (remote thread panicked)");
                    None
                }
            };
            (pos, rem)
        })
    } else {
        (positive(), None)
    };
    let used = remote.is_some();
    let cond = cond?;
    let uncond = match remote {
        Some(value) => value,
        None => negative()?,
    };
    if [&cond, &uncond]
        .iter()
        .any(|v| v.words.len() != x.words.len() || v.format != x.format)
    {
        return Err("CFG shape mismatch".into());
    }
    let out: Vec<f32> = uncond
        .values()
        .zip(cond.values())
        .map(|(u, c)| u + guidance * (c - u))
        .collect();
    if !out.iter().all(|v| v.is_finite()) {
        return Err("nonfinite CFG output".into());
    }
    Ok((out, used))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stale_authenticated_reply() -> Result<()> {
        let l = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = l.local_addr()?;
        let server = std::thread::spawn(move || -> Result<()> {
            let end = Instant::now() + Duration::from_secs(2);
            let mut link = Link::new(l.accept()?.0, &key(b"fixture")?, false, end)?;
            link.seq = 1;
            let (mut tag, _) = link.receive(false, end)?;
            tag.session ^= 1;
            link.send(
                Frame::Tree(DraftBatch {
                    nodes: vec![DraftNode {
                        parent: 0,
                        token: 9,
                    }],
                }),
                tag,
                end,
            )
        });
        let mut client = MeshDraftPeer::new(addr, b"fixture", Duration::from_secs(2))?;
        let q = DraftRequest {
            position: 1,
            budget: 1,
            suffix: vec![2],
        };
        let err = client.propose(&q, prefix_hash(&q.suffix)).unwrap_err();
        server.join().unwrap()?;
        assert_eq!(err.to_string(), "stale reply");
        Ok(())
    }
}
