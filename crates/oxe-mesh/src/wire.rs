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
    N0,
    Relay(String),
}
pub async fn endpoint(mode: &Network) -> Result<Endpoint> {
    let b = match mode {
        Network::Local => Endpoint::builder(presets::Minimal)
            .relay_mode(RelayMode::Disabled)
            .clear_ip_transports()
            .bind_addr("127.0.0.1:0")?,
        Network::N0 => Endpoint::builder(presets::N0),
        Network::Relay(url) if url.starts_with("https://") => {
            Endpoint::builder(presets::N0).relay_mode(RelayMode::custom([url.parse()?]))
        }
        _ => return Err("expected HTTPS relay".into()),
    };
    Ok(b.alpns(vec![ALPN.to_vec()]).bind().await?)
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct Plan {
    version: u8,
    model: String,
    tokenizer: String,
    layers: Range<usize>,
    context: usize,
    strict: bool,
    backend: String,
    kv_layout: String,
    dtype: String,
    pub codec: Codec,
    memory_budget: usize,
    payload_limit: usize,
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
        PrefillChunk { tokens, width, .. }
        | VerifyBurst { tokens, width, .. }
        | Output { tokens, width, .. }
            if (1..=CTX).contains(&tokens) && [D, V].contains(&width) =>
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
    session(conn, range).await
}
async fn session(conn: Connection, range: Range<usize>) -> Result<()> {
    let (mut tx, mut rx) = timeout(DEADLINE, conn.accept_bi()).await??;
    let (mut h, _, _) = timeout(DEADLINE, read(&mut rx)).await??;
    let codec = match &h.op {
        Prepare(p)
            if h.sequence == 0
                && p.codec.strict()
                && range.start > 0
                && range.start < range.end
                && range.end <= L
                && *p == Plan::new(range.clone(), p.codec) =>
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
    let mut stage = Stage::new(range.clone())?;
    let mut committed = 0;
    let mut pending = false;
    h.op = Ready;
    write(&mut tx, &h, &[]).await?;
    loop {
        let (next, b, _) = timeout(DEADLINE, read(&mut rx)).await??;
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
                if pending
                    || width != D
                    || base_pos != stage.pos()
                    || tokens == 0
                    || tokens > CTX - base_pos
                    || (burst && (tokens > 33 || committed != base_pos))
                {
                    return Err("invalid step".into());
                }
                let x = codec.decode(&b, tokens * D, D)?;
                let t = Instant::now();
                let y = stage.run(&x)?;
                let compute_ns = t.elapsed().as_nanos() as u64;
                let width = if range.end == L { V } else { D };
                reply = codec.encode(&y, width)?;
                pending = burst;
                Output {
                    tokens,
                    width,
                    compute_ns,
                }
            }
            Commit { accepted_count } if accepted_count <= stage.pos() - committed => {
                committed += accepted_count;
                stage.rewind(committed);
                pending = false;
                Ack { pos: stage.pos() }
            }
            Rollback => {
                stage.rewind(committed);
                pending = false;
                Ack { pos: stage.pos() }
            }
            Cancel => {
                stage.rewind(0);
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
