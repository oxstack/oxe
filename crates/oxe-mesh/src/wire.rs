//! One authenticated stream owns one epoch. No reusable worker KV survives stream loss.
use crate::{
    codec::Codec,
    stage::{Stage, CTX, D, L, V},
    Result,
};
use iroh::{
    endpoint::{presets, Connection, RecvStream, SendStream},
    Endpoint, EndpointId, RelayMode,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    ops::Range,
    time::{Duration, Instant},
};
use tokio::time::timeout;

pub const ALPN: &[u8] = b"oxe/mesh/1";
pub const LIMIT: usize = 1024 * 1024;
const BUDGET: usize = 8 * LIMIT;
pub(crate) const DEADLINE: Duration = Duration::from_secs(10);
pub enum Network {
    Local,
    Direct(std::net::SocketAddr),
    N0,
    Relay(String),
}
pub async fn endpoint(mode: &Network) -> Result<Endpoint> {
    build_endpoint(mode, false).await
}
/// The preview requires the hybrid group on both ends, without classical fallback.
pub async fn handoff_endpoint(mode: &Network) -> Result<Endpoint> {
    build_endpoint(mode, true).await
}
async fn build_endpoint(mode: &Network, hybrid: bool) -> Result<Endpoint> {
    let mut b = match mode {
        Network::Local => Endpoint::builder(presets::Minimal)
            .relay_mode(RelayMode::Disabled)
            .clear_ip_transports()
            .bind_addr("127.0.0.1:0")?,
        Network::Direct(addr) => Endpoint::builder(presets::Minimal)
            .relay_mode(RelayMode::Disabled)
            .clear_ip_transports()
            .bind_addr(*addr)?,
        Network::N0 => Endpoint::builder(presets::N0),
        Network::Relay(url) if url.starts_with("https://") => {
            Endpoint::builder(presets::N0).relay_mode(RelayMode::custom([url.parse()?]))
        }
        _ => return Err("expected HTTPS relay".into()),
    };
    if hybrid {
        const X25519_ML_KEM_768: u16 = 0x11ec;
        let mut provider = iroh::tls::default_provider();
        std::sync::Arc::make_mut(&mut provider)
            .kx_groups
            .retain(|g| u16::from(g.name()) == X25519_ML_KEM_768);
        if provider.kx_groups.is_empty() {
            return Err("missing X25519MLKEM768".into());
        }
        b = b.crypto_provider(provider);
    }
    Ok(b.alpns(vec![ALPN.to_vec()]).bind().await?)
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct Plan {
    pub version: u8,
    pub model: String,
    pub tokenizer: String,
    pub layers: Range<usize>,
    pub context: usize,
    pub strict: bool,
    pub backend: String,
    pub kv_layout: String,
    pub dtype: String,
    pub codec: Codec,
    pub memory_budget: usize,
    pub payload_limit: usize,
}
impl Plan {
    pub fn new(layers: Range<usize>, codec: Codec) -> Self {
        Self {
            version: 1,
            model: crate::stage::model_digest().clone(),
            tokenizer: format!("{:x}", Sha256::digest((0..V as u8).collect::<Vec<_>>())),
            layers,
            context: CTX,
            strict: true,
            backend: "scalar-v1".into(),
            kv_layout: "token-head-8-f32".into(),
            dtype: "f32le".into(),
            codec,
            memory_budget: BUDGET,
            payload_limit: LIMIT,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "SCREAMING_SNAKE_CASE")]
pub(crate) enum Op {
    Prepare(Plan),
    Ready,
    StreamKv {
        codec: KvCodec,
    },
    FetchGroup {
        id: u64,
        lanes: usize,
    },
    GroupDone {
        id: u64,
        checksum: u64,
    },
    FetchKv {
        codec: KvCodec,
    },
    KvHandoff {
        offset: usize,
        codec: KvCodec,
        shape: [usize; 5],
        dtype: String,
        checksum: u64,
        encode_ns: u64,
    },
    Diagonal {
        base: usize,
        rows: usize,
        width: usize,
    },
    TileDone {
        pos: usize,
        compute_ns: u64,
    },
    Reject,
    PrefillChunk {
        base_pos: usize,
        tokens: usize,
        width: usize,
    },
    VerifyBurst {
        base_pos: usize,
        tokens: usize,
        width: usize,
    },
    Output {
        tokens: usize,
        width: usize,
        compute_ns: u64,
    },
    Commit {
        accepted_count: usize,
    },
    Rollback,
    Rewind {
        valid_len: usize,
    },
    Cancel,
    Ack {
        pos: usize,
    },
}
use Op::*;
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Header {
    pub request_id: u64,
    pub epoch: u64,
    pub sequence: u64,
    pub payload_bytes: usize,
    #[serde(flatten)]
    pub op: Op,
}
impl Header {
    pub fn key(&self) -> (u64, u64, u64) {
        (self.request_id, self.epoch, self.sequence)
    }
}
pub(crate) async fn write(tx: &mut SendStream, h: &Header, b: &[u8]) -> Result<usize> {
    let j = serde_json::to_vec(h)?;
    if j.len() > 65536 || b.len() != h.payload_bytes || b.len() > LIMIT {
        return Err("invalid frame".into());
    }
    tx.write_all(&(j.len() as u32).to_le_bytes()).await?;
    tx.write_all(&j).await?;
    tx.write_all(b).await?;
    Ok(4 + j.len() + b.len())
}
pub(crate) async fn read(rx: &mut RecvStream) -> Result<(Header, Vec<u8>, usize)> {
    read_for(rx, None).await
}
pub(crate) async fn read_for(
    rx: &mut RecvStream,
    shape: Option<(usize, usize)>,
) -> Result<(Header, Vec<u8>, usize)> {
    let mut len = [0; 4];
    rx.read_exact(&mut len).await?;
    let n = u32::from_le_bytes(len) as usize;
    if n > 65536 {
        return Err("header too large".into());
    }
    let mut j = vec![0; n];
    rx.read_exact(&mut j).await?;
    let h: Header = serde_json::from_slice(&j)?;
    let cap = match h.op {
        KvHandoff { .. } => LIMIT,
        Diagonal { rows, width, .. }
            if shape.is_some_and(|(m, w)| {
                w == width
                    && rows > 0
                    && rows <= m
                    && rows <= 256
                    && (1..=LIMIT / 4).contains(&width)
            }) =>
        {
            (rows * width * 4).min(LIMIT)
        }
        TileDone { .. } if shape.is_some() => LIMIT,
        PrefillChunk { tokens, width, .. }
        | VerifyBurst { tokens, width, .. }
        | Output { tokens, width, .. }
            if match shape {
                None => (1..=CTX).contains(&tokens) && [D, V].contains(&width),
                Some((max, w)) => {
                    (1..=max.min(CTX)).contains(&tokens) && width == w && w <= LIMIT / 4
                }
            } =>
        {
            zstd::zstd_safe::compress_bound(tokens * width * 4).min(LIMIT)
        }
        _ => 0,
    };
    if h.payload_bytes > cap {
        return Err("payload too large".into());
    }
    let mut b = vec![0; h.payload_bytes];
    rx.read_exact(&mut b).await?;
    Ok((h, b, 4 + n))
}

/// Accept a single pinned coordinator. The caller assigns the expected shard locally.
pub async fn serve(ep: &Endpoint, peer: EndpointId, range: Range<usize>) -> Result<()> {
    let conn = timeout(DEADLINE, ep.accept().await.ok_or("endpoint closed")?).await??;
    if conn.remote_id() != peer || conn.alpn() != ALPN {
        return Err("unauthorized".into());
    }
    if range.start == 0 || range.start >= range.end || range.end > L {
        return Err("invalid range".into());
    }
    session(conn, &mut Stage::new(range.clone())?, range).await
}

pub(crate) fn frame_rows(width: usize) -> usize {
    (LIMIT - 8192) / (4 * width)
}
pub trait LayerShardBackend {
    fn pos(&self) -> usize;
    fn rewind(&mut self, pos: usize) -> Result<()>;
    fn hidden(&mut self, x: Vec<f32>) -> Result<Vec<f32>>;
}
pub(crate) trait Worker: LayerShardBackend {
    fn plan(&self, range: Range<usize>, codec: Codec) -> Plan;
    fn widths(&self, end: usize) -> (usize, usize);
    fn passes(&self) -> usize {
        1
    }
    fn max_rows(&self) -> usize;
}
impl LayerShardBackend for Stage {
    fn pos(&self) -> usize {
        Stage::pos(self)
    }
    fn rewind(&mut self, pos: usize) -> Result<()> {
        Stage::rewind(self, pos);
        Ok(())
    }
    fn hidden(&mut self, x: Vec<f32>) -> Result<Vec<f32>> {
        self.run(&x)
    }
}
impl Worker for Stage {
    fn plan(&self, r: Range<usize>, c: Codec) -> Plan {
        Plan::new(r, c)
    }
    fn widths(&self, end: usize) -> (usize, usize) {
        (D, if end == L { V } else { D })
    }
    fn max_rows(&self) -> usize {
        CTX
    }
}
pub(crate) async fn session(
    conn: Connection,
    stage: &mut impl Worker,
    range: Range<usize>,
) -> Result<()> {
    let (input, output) = stage.widths(range.end);
    let rows = stage.max_rows();
    let shape = Some((rows, input));
    let (mut tx, mut rx) = timeout(DEADLINE, conn.accept_bi()).await??;
    let (mut h, _, _) = timeout(DEADLINE, read(&mut rx)).await??;
    let codec = match &h.op {
        Prepare(p)
            if h.sequence == 0
                && p.codec.strict()
                && range.start > 0
                && range.start < range.end
                && *p == stage.plan(range.clone(), p.codec) =>
        {
            p.codec
        }
        _ => {
            h.op = Reject;
            h.payload_bytes = 0;
            write(&mut tx, &h, &[]).await?;
            tx.finish()?;
            let _ = timeout(DEADLINE, tx.stopped()).await;
            return Err("incompatible plan".into());
        }
    };
    let plan = stage.plan(range.clone(), codec);
    let context = plan.context;
    let mut committed = 0;
    let mut pending = false;
    let mut pass = 0;
    let mut first = None;
    h.op = Ready;
    write(&mut tx, &h, &[]).await?;
    loop {
        let (next, b, _) = timeout(DEADLINE, read_for(&mut rx, shape)).await??;
        if next.key() != (h.request_id, h.epoch, h.sequence + 1) {
            return Err("stale or unordered step".into());
        }
        h = next;
        let mut reply = vec![];
        let done = h.op == Cancel;
        h.op = match h.op {
            PrefillChunk {
                base_pos,
                tokens,
                width,
            }
            | VerifyBurst {
                base_pos,
                tokens,
                width,
            } => {
                let burst = matches!(h.op, VerifyBurst { .. });
                if pass == 0 {
                    first = Some((tokens, burst));
                }
                if first != Some((tokens, burst))
                    || pending
                    || width != input
                    || tokens > rows
                    || base_pos != stage.pos()
                    || tokens == 0
                    || tokens > context - base_pos
                    || (burst && (tokens > 33 || committed != base_pos))
                {
                    return Err("invalid step".into());
                }
                let x = codec.decode(&b, tokens * input, input)?;
                let t = Instant::now();
                let y = stage.hidden(x)?;
                let compute_ns = t.elapsed().as_nanos() as u64;
                pass = (pass + 1) % stage.passes();
                let width = if pass == 0 { output } else { input };
                if y.len() != tokens * width {
                    return Err("invalid stage shape".into());
                }
                // A vocabulary row fits the existing 1 MiB frame. Split large outputs
                // at row boundaries, retaining the identity of the originating RPC.
                let per_frame = frame_rows(width);
                let mut chunks = y.chunks(per_frame * width).peekable();
                let last = loop {
                    let chunk = chunks.next().ok_or("empty output")?;
                    if chunks.peek().is_none() {
                        break chunk;
                    }
                    let bytes = codec.encode(chunk, width)?;
                    let part = Header {
                        op: Output {
                            tokens: per_frame,
                            width,
                            compute_ns,
                        },
                        payload_bytes: bytes.len(),
                        ..h
                    };
                    timeout(DEADLINE, write(&mut tx, &part, &bytes)).await??;
                };
                let tokens = last.len() / width;
                reply = codec.encode(last, width)?;
                pending = burst && pass == 0;
                Output {
                    tokens,
                    width,
                    compute_ns,
                }
            }
            Commit { accepted_count } if pass == 0 && accepted_count <= stage.pos() - committed => {
                committed += accepted_count;
                stage.rewind(committed)?;
                pass = 0;
                pending = false;
                Ack { pos: stage.pos() }
            }
            Rewind { valid_len } if valid_len <= committed && plan.version >= 2 => {
                stage.rewind(valid_len)?;
                committed = valid_len;
                pass = 0;
                pending = false;
                Ack { pos: valid_len }
            }
            Rollback => {
                stage.rewind(committed)?;
                pass = 0;
                pending = false;
                Ack { pos: stage.pos() }
            }
            Cancel => {
                stage.rewind(0)?;
                Ack { pos: stage.pos() }
            }
            _ => return Err("unexpected opcode".into()),
        };
        h.payload_bytes = reply.len();
        timeout(DEADLINE, write(&mut tx, &h, &reply)).await??;
        if done {
            tx.finish()?;
            let _ = timeout(DEADLINE, tx.stopped()).await;
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn rejects_lengths_without_waiting_for_body() -> Result<()> {
        let a = endpoint(&Network::Local).await?;
        let b = endpoint(&Network::Local).await?;
        let receiver = async {
            let conn = b.accept().await.ok_or("closed")?.await?;
            let (_, mut rx) = conn.accept_bi().await?;
            let err = read(&mut rx).await.unwrap_err();
            assert_eq!(err.to_string(), "header too large");
            let (_, mut rx) = conn.accept_bi().await?;
            let err = read(&mut rx).await.unwrap_err();
            assert_eq!(err.to_string(), "payload too large");
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
        };
        let sender = async {
            let conn = a.connect(b.addr(), ALPN).await?;
            let (mut tx, _) = conn.open_bi().await?;
            tx.write_all(&65537u32.to_le_bytes()).await?;
            let (mut next, _) = conn.open_bi().await?;
            let h = Header {
                request_id: 42,
                epoch: 1,
                sequence: 1,
                payload_bytes: usize::MAX,
                op: VerifyBurst {
                    tokens: 1,
                    width: D,
                    base_pos: 0,
                },
            };
            let j = serde_json::to_vec(&h)?;
            next.write_all(&(j.len() as u32).to_le_bytes()).await?;
            next.write_all(&j).await?;
            conn.closed().await;
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
        };
        timeout(DEADLINE, async { tokio::try_join!(receiver, sender) }).await??;
        Ok(())
    }

    #[tokio::test]
    async fn stale_epoch_fails_closed() -> Result<()> {
        let a = endpoint(&Network::Local).await?;
        let b = endpoint(&Network::Local).await?;
        let client = async {
            let conn = a.connect(b.addr(), ALPN).await?;
            let (mut tx, mut rx) = conn.open_bi().await?;
            let mut h = Header {
                request_id: 1,
                epoch: 9,
                sequence: 0,
                payload_bytes: 0,
                op: Prepare(Plan::new(3..6, Codec::Fp32Raw)),
            };
            write(&mut tx, &h, &[]).await?;
            assert_eq!(read(&mut rx).await?.0.op, Ready);
            h.sequence = 1;
            h.epoch = 8;
            h.op = Rollback;
            write(&mut tx, &h, &[]).await?;
            assert!(read(&mut rx).await.is_err());
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
        };
        let (worker, client) = tokio::join!(serve(&b, a.id(), 3..6), client);
        client?;
        assert_eq!(worker.unwrap_err().to_string(), "stale or unordered step");
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum KvCodec {
    Raw,
    ByteShuffleZstd,
}
pub(crate) const KV_FRAME: usize = LIMIT - 8192;

impl KvCodec {
    pub(crate) fn encode(self, x: &[u8]) -> Result<Vec<u8>> {
        if x.len() > KV_FRAME || !x.len().is_multiple_of(2) {
            return Err("invalid KV block".into());
        }
        if self == Self::Raw {
            return Ok(x.to_vec());
        }
        let mut bytes = vec![0; x.len()];
        let (lo, hi) = bytes.split_at_mut(x.len() / 2);
        for (i, pair) in x.as_chunks::<2>().0.iter().enumerate() {
            lo[i] = pair[0];
            hi[i] = pair[1];
        }
        Ok(zstd::bulk::compress(&bytes, 1)?)
    }
    pub(crate) fn decode(self, x: &[u8], dst: &mut [u8]) -> Result<()> {
        if dst.len() > KV_FRAME || !dst.len().is_multiple_of(2) {
            return Err("invalid KV block".into());
        }
        if self == Self::Raw {
            if dst.len() != x.len() {
                return Err("short raw KV".into());
            }
            dst.copy_from_slice(x);
        } else {
            let mut decoder = zstd::bulk::Decompressor::new()?;
            decoder.window_log_max(20)?;
            let bytes = decoder.decompress(x, dst.len())?;
            if bytes.len() != dst.len() {
                return Err("short compressed KV".into());
            }
            let (lo, hi) = bytes.split_at(dst.len() / 2);
            for (i, pair) in dst.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                pair[0] = lo[i];
                pair[1] = hi[i];
            }
        }
        Ok(())
    }
}

pub(crate) async fn send_kv(
    tx: &mut SendStream,
    h: &Header,
    p: model::engine::KvSlicePayload,
    codec: KvCodec,
) -> Result<()> {
    let shape = [p.layers.start, p.layers.end, p.positions, p.heads, p.dim];
    for (i, x) in p.bytes.chunks(KV_FRAME).enumerate() {
        let t = Instant::now();
        let b = codec.encode(x)?;
        let op = KvHandoff {
            offset: i * KV_FRAME,
            codec,
            shape,
            dtype: p.dtype.clone(),
            checksum: p.checksum,
            encode_ns: t.elapsed().as_nanos() as u64,
        };
        timeout(
            DEADLINE,
            write(
                tx,
                &Header {
                    op,
                    payload_bytes: b.len(),
                    ..*h
                },
                &b,
            ),
        )
        .await??;
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn kv_blocks_preserve_all_half_patterns() {
    let bytes: Vec<_> = (0..=u16::MAX)
        .flat_map(u16::to_le_bytes)
        .cycle()
        .take(KV_FRAME)
        .collect();
    for codec in [KvCodec::Raw, KvCodec::ByteShuffleZstd] {
        let b = codec.encode(&bytes).unwrap();
        assert!(b.len() <= LIMIT);
        let mut dst = vec![0; bytes.len()];
        assert!(codec.decode(&b[..b.len() - 1], &mut dst).is_err());
        codec.decode(&b, &mut dst).unwrap();
        assert_eq!(dst, bytes);
    }
}
