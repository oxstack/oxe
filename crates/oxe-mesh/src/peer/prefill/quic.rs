// SPDX-License-Identifier: MIT
//! One ordered OXF2 bidirectional stream per pinned QUIC connection.
use super::*;
use crate::wire::{ALPN, DEADLINE};
use iroh::{
    endpoint::{Connection, RecvStream, SendStream},
    EndpointId,
};
use tokio::time::timeout;

pub(super) struct Quic {
    _conn: Connection,
    tx: SendStream,
    rx: RecvStream,
    key: hmac::Key,
    runtime: tokio::runtime::Handle,
}
impl Quic {
    async fn open(conn: Connection, pin: EndpointId, secret: &[u8], client: bool) -> Result<Self> {
        if conn.remote_id() != pin || conn.alpn() != ALPN {
            return Err("unexpected QUIC peer".into());
        }
        let mut binding = [0; 32];
        conn.export_keying_material(&mut binding, b"EXPORTER-oxe-oxf2", b"")
            .map_err(|_| "QUIC binding")?;
        let key = key(hmac::sign(&key(secret)?, &binding).as_ref())?;
        let (tx, rx) = if client {
            timeout(DEADLINE, conn.open_bi()).await??
        } else {
            timeout(DEADLINE, conn.accept_bi()).await??
        };
        Ok(Self {
            _conn: conn,
            tx,
            rx,
            key,
            runtime: tokio::runtime::Handle::current(),
        })
    }
    async fn send(&mut self, frame: Frame, tag: Tag) -> Result<()> {
        let mut bytes = frame.encode(tag);
        bytes.extend(hmac::sign(&self.key, &bytes).as_ref());
        self.tx.write_all(&bytes).await?;
        Ok(())
    }
    async fn receive(&mut self, kind: u8, tag: Tag) -> Result<Vec<u8>> {
        let mut header = [0; HEADER];
        self.rx.read_exact(&mut header).await?;
        let n = u32::from_le_bytes(header[5..9].try_into()?) as usize;
        let expected = Frame::PrefillV2(vec![]).encode(tag);
        if n > LIMIT || &header[..4] != b"OXF2" || header[4] != kind || header[9..] != expected[9..]
        {
            return Err("unexpected QUIC header".into());
        }
        let mut bytes = header.to_vec();
        bytes.resize(HEADER + n + 32, 0);
        self.rx.read_exact(&mut bytes[HEADER..]).await?;
        let (msg, mac) = bytes.split_at(HEADER + n);
        hmac::verify(&self.key, msg, mac).map_err(|_| "authentication failed")?;
        Ok(msg[HEADER..].to_vec())
    }
    pub(super) fn exchange(&mut self, tag: Tag, data: Vec<u8>) -> Result<Vec<u8>> {
        self.runtime.clone().block_on(timeout_rpc(self, tag, data))
    }
}
async fn timeout_rpc(q: &mut Quic, tag: Tag, data: Vec<u8>) -> Result<Vec<u8>> {
    timeout(DEADLINE, async {
        q.send(Frame::PrefillV2(data), tag).await?;
        q.receive(10, tag).await
    })
    .await?
}
/// Supply fresh connections and run the resulting blocking pipeline on a
/// blocking thread while the endpoint runtime drives network progress.
impl Stream {
    pub async fn quic(
        peers: Vec<(Connection, EndpointId)>,
        cuts: &[u32],
        secret: &[u8],
    ) -> Result<Self> {
        if !(1..=8).contains(&peers.len())
            || cuts.len() != peers.len() + 1
            || cuts.windows(2).any(|p| p[0] >= p[1])
        {
            return Err("invalid layer cuts".into());
        }
        let mut links = Vec::new();
        for (conn, pin) in peers {
            links.push(Hop::Quic(Box::new(
                Quic::open(conn, pin, secret, true).await?,
            )));
        }
        Ok(Self {
            peers: links,
            cuts: cuts.to_vec(),
        })
    }
}
pub async fn serve(
    conn: Connection,
    pin: EndpointId,
    secret: &[u8],
    tag: Tag,
    worker: &mut impl Worker,
) -> Result<()> {
    let mut q = Quic::open(conn, pin, secret, false).await?;
    let session = Session(worker);
    let worker = &mut *session.0;
    let mut pos = 0;
    loop {
        let data = timeout(DEADLINE, q.receive(9, tag)).await??;
        let c = Chunk::decode(tag, &data)?;
        if c.shape.epoch != tag.epoch || c.shape.position != pos {
            return Err("unexpected QUIC chunk".into());
        }
        if pos == 0 {
            worker.on_authenticated()?;
        }
        let shape = c.shape;
        let y = worker.prefill_v2(tag, c)?;
        let output = shape.encode(tag, &y)?;
        timeout(DEADLINE, q.send(Frame::PrefilledV2(output), tag)).await??;
        pos += shape.rows as u64;
    }
}
