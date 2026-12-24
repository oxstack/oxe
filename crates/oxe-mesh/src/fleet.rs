//! One ordered stream per speculative session or CFG branch. The caller
//! authenticates the peer and binds model/tokenizer and conditioning handles
//! out of band. Raw TCP is only suitable for a trusted link.
use crate::{
    wire::{DEADLINE, LIMIT},
    Result,
};
pub use oxe_silicon_abi::OxeBackendIdentity as BackendIdentity;
use std::io::{ErrorKind, Read};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
    net::TcpStream,
    time::timeout,
};

const MAGIC: &[u8; 4] = b"OXF1";
const HEADER: usize = 57;
const MAX_NODES: u32 = 256;
const MAX_PREFIX: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tag {
    pub session: u64,
    pub epoch: u64,
    /// Target verifier identity. A drafter never imports its own KV into this backend.
    pub identity: BackendIdentity,
    pub fast_taint_pos: u64,
}
impl Tag {
    fn words(self) -> [u64; 6] {
        [
            self.session,
            self.epoch,
            self.identity.backend,
            self.identity.kv_layout,
            self.identity.arithmetic,
            self.fast_taint_pos,
        ]
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshDraftRequest {
    /// Verified prefix length including the supplied suffix.
    pub position: u64,
    pub suffix: Vec<u32>,
    pub budget: u32,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftNode {
    /// Zero denotes the root, other parents are one-based earlier node indices.
    pub parent: u32,
    pub token: u32,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshDraftTree {
    pub nodes: Vec<DraftNode>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshVerifyFeedback {
    /// One-based last accepted node, or zero if no matches.
    pub accepted: u32,
    pub target_token: u32,
}
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Branch {
    Conditional = 0,
    Unconditional = 1,
}
/// FP32 little-endian words. Preserve every bit, including negative zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshCfgSplitRequest {
    pub step: u32,
    pub branch: Branch,
    pub conditioning: u64,
    pub latent: Vec<u8>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshCfgLatentResponse {
    pub step: u32,
    pub branch: Branch,
    pub prediction: Vec<u8>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Frame {
    Draft(MeshDraftRequest),
    Tree(MeshDraftTree),
    Feedback(MeshVerifyFeedback),
    Split(MeshCfgSplitRequest),
    Latent(MeshCfgLatentResponse),
    PrefillV2(Vec<u8>),
    PrefilledV2(Vec<u8>),
    Forward(crate::peer::HiddenSlab),
    Forwarded(crate::peer::HiddenSlab),
    Cancel,
}
#[derive(Clone, Copy)]
enum State {
    Idle,
    Tree(bool, u32),
    Feedback(bool, u32),
    Latent(bool, u32, Branch, usize),
    Closed,
}
impl State {
    fn advance(self, f: &Frame, sending: bool, tag: Tag) -> Result<Self> {
        use State::*;
        Ok(match (self, f) {
            (Closed, _) => return Err("stream closed".into()),
            (_, Frame::Cancel) => Closed,
            (Idle, Frame::Draft(q))
                if (1..=MAX_NODES).contains(&q.budget)
                    && (1..=MAX_PREFIX).contains(&q.suffix.len())
                    && q.suffix.len() as u64 <= q.position
                    && q.position <= tag.fast_taint_pos
                    && q.position.checked_add(q.budget as u64 + 1).is_some() =>
            {
                Tree(!sending, q.budget)
            }
            (Tree(dir, n), Frame::Tree(t))
                if sending == dir
                    && !t.nodes.is_empty()
                    && t.nodes.len() <= n as usize
                    && t.nodes
                        .iter()
                        .enumerate()
                        .all(|(i, x)| x.parent as usize <= i) =>
            {
                Feedback(!dir, t.nodes.len() as u32)
            }
            (Feedback(dir, n), Frame::Feedback(v)) if sending == dir && v.accepted <= n => Idle,
            (Idle, Frame::Split(q))
                if q.latent.len() <= LIMIT - 16
                    && !q.latent.is_empty()
                    && q.latent.len().is_multiple_of(4) =>
            {
                Latent(!sending, q.step, q.branch, q.latent.len())
            }
            (Latent(dir, step, branch, n), Frame::Latent(r))
                if sending == dir
                    && (r.step, r.branch, r.prediction.len()) == (step, branch, n) =>
            {
                Idle
            }
            _ => return Err("invalid transition, shape or strict prefix".into()),
        })
    }
}

impl Frame {
    pub(crate) fn encode(&self, tag: Tag) -> Vec<u8> {
        let mut b = Vec::with_capacity(HEADER + 128);
        b.extend(MAGIC);
        b.extend([0; 5]);
        for n in tag.words() {
            b.extend(n.to_le_bytes())
        }
        let kind = match self {
            Self::Draft(q) => {
                b.extend(q.position.to_le_bytes());
                b.extend(q.budget.to_le_bytes());
                for t in &q.suffix {
                    b.extend(t.to_le_bytes())
                }
                1
            }
            Self::Tree(t) => {
                for x in &t.nodes {
                    b.extend(x.parent.to_le_bytes());
                    b.extend(x.token.to_le_bytes())
                }
                2
            }
            Self::Feedback(v) => {
                b.extend(v.accepted.to_le_bytes());
                b.extend(v.target_token.to_le_bytes());
                3
            }
            Self::Split(q) => {
                b.extend(q.step.to_le_bytes());
                b.push(q.branch as u8);
                b.extend(q.conditioning.to_le_bytes());
                b.extend(&q.latent);
                4
            }
            Self::Latent(r) => {
                b.extend(r.step.to_le_bytes());
                b.push(r.branch as u8);
                b.extend(&r.prediction);
                5
            }
            Self::Forward(s) | Self::Forwarded(s) => {
                b.extend(s.epoch.to_le_bytes());
                b.extend(s.position.to_le_bytes());
                b.extend(s.start.to_le_bytes());
                b.extend(s.end.to_le_bytes());
                b.push(s.hidden.format as u8);
                for w in &s.hidden.words {
                    b.extend(w.to_le_bytes());
                }
                if matches!(self, Self::Forward(_)) {
                    7
                } else {
                    8
                }
            }
            Self::PrefillV2(data) | Self::PrefilledV2(data) => {
                b[..4].copy_from_slice(b"OXF2");
                b.extend(data);
                if matches!(self, Self::PrefillV2(_)) {
                    9
                } else {
                    10
                }
            }
            Self::Cancel => 6,
        };
        b[4] = kind;
        let len = (b.len() - HEADER) as u32;
        b[5..9].copy_from_slice(&len.to_le_bytes());
        b
    }
    pub(crate) fn decode(kind: u8, mut body: &[u8]) -> Result<Self> {
        fn branch(b: &mut &[u8]) -> Result<Branch> {
            match take::<1>(b)?[0] {
                0 => Ok(Branch::Conditional),
                1 => Ok(Branch::Unconditional),
                _ => Err("invalid CFG branch".into()),
            }
        }
        Ok(match kind {
            1 => {
                let position = u64::from_le_bytes(take(&mut body)?);
                let budget = word(&mut body)?;
                let mut suffix = vec![];
                while !body.is_empty() {
                    suffix.push(word(&mut body)?)
                }
                Self::Draft(MeshDraftRequest {
                    position,
                    budget,
                    suffix,
                })
            }
            2 => {
                let mut nodes = vec![];
                while !body.is_empty() {
                    nodes.push(DraftNode {
                        parent: word(&mut body)?,
                        token: word(&mut body)?,
                    })
                }
                Self::Tree(MeshDraftTree { nodes })
            }
            3 => Self::Feedback(MeshVerifyFeedback {
                accepted: word(&mut body)?,
                target_token: word(&mut body)?,
            }),
            4 => Self::Split(MeshCfgSplitRequest {
                step: word(&mut body)?,
                branch: branch(&mut body)?,
                conditioning: u64::from_le_bytes(take(&mut body)?),
                latent: body.to_vec(),
            }),
            5 => Self::Latent(MeshCfgLatentResponse {
                step: word(&mut body)?,
                branch: branch(&mut body)?,
                prediction: body.to_vec(),
            }),
            7 | 8 => {
                let slab = crate::peer::HiddenSlab {
                    epoch: u64::from_le_bytes(take(&mut body)?),
                    position: u64::from_le_bytes(take(&mut body)?),
                    start: word(&mut body)?,
                    end: word(&mut body)?,
                    hidden: crate::peer::TensorSlab::decode(body)?,
                };
                if kind == 7 {
                    Self::Forward(slab)
                } else {
                    Self::Forwarded(slab)
                }
            }
            9 => Self::PrefillV2(body.to_vec()),
            10 => Self::PrefilledV2(body.to_vec()),
            6 => Self::Cancel,
            _ => return Err("unknown kind".into()),
        })
    }
}
fn take<const N: usize>(b: &mut &[u8]) -> Result<[u8; N]> {
    let mut bytes = [0; N];
    Read::read_exact(b, &mut bytes)?;
    Ok(bytes)
}
fn word(b: &mut &[u8]) -> Result<u32> {
    Ok(u32::from_le_bytes(take(b)?))
}
fn header(mut b: &[u8], tag: Tag) -> Result<(u8, usize)> {
    if &take::<4>(&mut b)? != MAGIC {
        return Err("wrong protocol".into());
    }
    let kind = take::<1>(&mut b)?[0];
    let len = word(&mut b)? as usize;
    for n in tag.words() {
        if take::<8>(&mut b)? != n.to_le_bytes() {
            return Err("stale or mismatched fleet tag".into());
        }
    }
    let valid = match kind {
        1 => (16..=12 + 4 * MAX_PREFIX).contains(&len) && len.is_multiple_of(4),
        2 => (8..=8 * MAX_NODES as usize).contains(&len) && len.is_multiple_of(8),
        3 => len == 8,
        4 | 5 => len <= LIMIT,
        6 => len == 0,
        _ => false,
    };
    if !valid {
        return Err("invalid fleet frame size".into());
    }
    Ok((kind, len))
}

/// Taking the stream across await makes partial writes, cancelled reads,
/// timeouts and invalid frames terminal. Reconnect with a fresh epoch.
pub struct Fleet<S> {
    io: Option<S>,
    tag: Tag,
    state: State,
}
impl Fleet<TcpStream> {
    pub fn tcp(io: TcpStream, tag: Tag) -> Self {
        let _ = io.set_nodelay(true);
        Self::new(io, tag)
    }
}
impl<S: AsyncRead + AsyncWrite + Unpin> Fleet<S> {
    pub fn new(io: S, tag: Tag) -> Self {
        Self {
            io: Some(io),
            tag,
            state: State::Idle,
        }
    }
    fn take_io(&mut self) -> Result<S> {
        self.io
            .take()
            .ok_or_else(|| std::io::Error::from(ErrorKind::NotConnected).into())
    }
    fn commit(&mut self, io: S, next: State) {
        self.state = next;
        if !matches!(next, State::Closed) {
            self.io = Some(io)
        }
    }
    pub async fn send(&mut self, frame: &Frame) -> Result<()> {
        let mut io = self.take_io()?;
        let next = self.state.advance(frame, true, self.tag)?;
        let bytes = frame.encode(self.tag);
        timeout(DEADLINE, async {
            io.write_all(&bytes).await?;
            io.flush().await
        })
        .await??;
        self.commit(io, next);
        Ok(())
    }
    pub async fn recv(&mut self) -> Result<Frame> {
        let mut io = self.take_io()?;
        let frame = timeout(DEADLINE, async {
            let mut h = [0; HEADER];
            io.read_exact(&mut h).await?;
            let (kind, len) = header(&h, self.tag)?;
            let mut b = vec![0; len];
            io.read_exact(&mut b).await?;
            Frame::decode(kind, &b)
        })
        .await??;
        let next = self.state.advance(&frame, false, self.tag)?;
        self.commit(io, next);
        Ok(frame)
    }
}
