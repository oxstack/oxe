use crate::{
    adaptive::{Planner, Sam},
    codec::Codec,
    stage::{winner, Stage, CTX, D, L, V},
    wire::{self, Header, Op, Plan, DEADLINE},
    Result,
};
use iroh::{
    endpoint::{Connection, RecvStream, SendStream},
    Endpoint, EndpointAddr,
};
use std::time::{Duration, Instant};
use tokio::time::{sleep_until, timeout};

#[derive(Clone, Copy, Default)]
pub struct Link {
    pub rtt: Duration,
    pub mbps: u32,
}
pub(crate) type ChunkJob =
    tokio::task::JoinHandle<Result<(model::engine::KvSlicePayload, Transfer)>>;
pub(crate) struct Peer {
    input: usize,
    pub activation_bytes: usize,
    conn: Connection,
    tx: SendStream,
    rx: RecvStream,
    seq: u64,
    id: u64,
    epoch: u64,
    link: Link,
    codec: Codec,
    pub(crate) width: usize,
    pub compute: f64,
}
impl Peer {
    pub async fn prepare(
        ep: &Endpoint,
        addr: EndpointAddr,
        plan: Plan,
        link: Link,
        input: usize,
        width: usize,
        identity: (u64, u64),
    ) -> Result<Self> {
        let conn = timeout(DEADLINE, ep.connect(addr, wire::ALPN)).await??;
        let (tx, rx) = timeout(DEADLINE, conn.open_bi()).await??;
        let mut peer = Peer {
            conn,
            tx,
            rx,
            id: identity.0,
            epoch: identity.1,
            seq: 0,
            codec: plan.codec,
            link,
            width,
            compute: 0.,
            input,
            activation_bytes: 0,
        };
        if peer.rpc(Op::Prepare(plan), &[]).await?.0 != Op::Ready {
            return Err("prepare rejected".into());
        }
        Ok(peer)
    }
    async fn rpc(&mut self, op: Op, b: &[u8]) -> Result<(Op, Vec<f32>)> {
        timeout(DEADLINE, async {
            let h = Header {
                request_id: self.id,
                epoch: self.epoch,
                sequence: self.seq,
                payload_bytes: b.len(),
                op,
            };
            self.seq += 1;
            let start = Instant::now();
            let sent = wire::write(&mut self.tx, &h, b).await?;
            let rows = match h.op {
                Op::VerifyBurst { tokens, .. } | Op::PrefillChunk { tokens, .. } => tokens,
                _ => 0,
            };
            let mut bytes = sent;
            let mut y = Vec::new();
            let mut remaining = rows;
            let response = loop {
                let count = remaining.min(wire::frame_rows(self.width));
                let (r, payload, overhead) =
                    wire::read_for(&mut self.rx, Some((count, self.width))).await?;
                bytes += payload.len() + overhead;
                if r.key() != h.key() {
                    return Err("wrong response identity".into());
                }
                if rows == 0 {
                    break r.op;
                }
                match r.op {
                    Op::Output {
                        tokens,
                        width,
                        compute_ns,
                    } if tokens == count && width == self.width => {
                        y.extend(self.codec.decode(&payload, count * width, width)?);
                        remaining -= count;
                        if remaining == 0 {
                            break Op::Output {
                                tokens: rows,
                                width,
                                compute_ns,
                            };
                        }
                    }
                    _ => return Err("bad output".into()),
                }
            };
            let wire = if self.link.mbps == 0 {
                0.
            } else {
                bytes as f64 * 8e-6 / self.link.mbps as f64
            };
            let compute = match response {
                Op::Output { compute_ns, .. } => {
                    Duration::from_nanos(compute_ns).min(start.elapsed())
                }
                _ => Duration::ZERO,
            };
            let delay = self.link.rtt + Duration::from_secs_f64(wire);
            if !delay.is_zero() {
                sleep_until((start + delay + compute).into()).await
            }
            Ok((response, y))
        })
        .await?
    }
    pub async fn control(&mut self, op: Op, pos: usize) -> Result<()> {
        if self.rpc(op, &[]).await?.0 != (Op::Ack { pos }) {
            return Err("missing acknowledgment".into());
        }
        Ok(())
    }
    pub async fn step(
        &mut self,
        job: Option<(usize, Vec<f32>)>,
        verify: bool,
    ) -> Result<Option<(usize, Vec<f32>)>> {
        let Some((base_pos, x)) = job else {
            return Ok(None);
        };
        let tokens = x.len() / self.input;
        let op = if verify {
            Op::VerifyBurst {
                tokens,
                base_pos,
                width: self.input,
            }
        } else {
            Op::PrefillChunk {
                tokens,
                base_pos,
                width: self.input,
            }
        };
        let bytes = self.codec.encode(&x, self.input)?;
        self.activation_bytes += bytes.len();
        let (op, b) = self.rpc(op, &bytes).await?;
        match op {
            Op::Output {
                tokens: n,
                width,
                compute_ns,
            } if tokens == n && width == self.width => {
                self.compute = compute_ns as f64 / 1e6 / n as f64;
                Ok(Some((base_pos, b)))
            }
            _ => Err("bad output".into()),
        }
    }
}
pub struct Mesh {
    local: Stage,
    peers: Vec<Peer>,
    pub epoch: u64,
    valid: bool,
    pub planner: Planner,
    sam: Sam,
    pub rollback_acks: usize,
}
pub struct Burst {
    pub logits: Vec<f32>,
    pub emitted: Vec<u8>,
    pub accepted: usize,
}
impl Mesh {
    /// One local stage and one or two equally sized remote stages.
    pub async fn connect(
        ep: &Endpoint,
        addrs: &[EndpointAddr],
        codec: Codec,
        link: Link,
        id: u64,
        epoch: u64,
    ) -> Result<Self> {
        if !codec.strict() || !(1..=2).contains(&addrs.len()) {
            return Err("invalid mesh".into());
        }
        let stride = L / (addrs.len() + 1);
        let mut peers = vec![];
        for (i, addr) in addrs.iter().enumerate() {
            let end = (i + 2) * stride;
            let peer = Peer::prepare(
                ep,
                addr.clone(),
                Plan::new(end - stride..end, codec),
                link,
                D,
                if end == L { V } else { D },
                (id, epoch),
            )
            .await?;
            peers.push(peer);
        }
        let planner = Planner {
            rtt: link.rtt.as_secs_f64() * 1000. * (peers.len() + 1) as f64,
            stages: [0.01; 3],
            alpha: 0.75,
            draft: 0.001,
            mbps: if link.mbps == 0 {
                f64::INFINITY
            } else {
                link.mbps as f64
            },
            bytes_per_row: 4 * (D * (2 * peers.len() - 1) + V),
        };
        Ok(Self {
            local: Stage::new(0..stride)?,
            peers,
            epoch,
            valid: true,
            planner,
            sam: Sam::default(),
            rollback_acks: 0,
        })
    }
    pub fn pos(&self) -> usize {
        self.local.pos()
    }
    pub fn drop_last(&self) {
        self.peers
            .last()
            .unwrap()
            .conn
            .close(0u32.into(), b"fault injection")
    }
    async fn control(&mut self, op: Op) -> Result<()> {
        let pos = if op == Op::Cancel { 0 } else { self.pos() };
        let (a, b) = self.peers.split_at_mut(1);
        tokio::try_join!(a[0].control(op.clone(), pos), async {
            if let Some(p) = b.first_mut() {
                p.control(op, pos).await?
            }
            Ok(())
        })?;
        Ok(())
    }
    // A missing commit ACK invalidates the entire epoch even if a peer committed.
    // Best effort rewind on healthy streams, then close every connection.
    async fn abort(&mut self, base: usize) {
        self.local.rewind(base);
        for peer in &mut self.peers {
            if peer.conn.close_reason().is_none()
                && matches!(
                    timeout(Duration::from_millis(500), peer.control(Op::Rollback, base)).await,
                    Ok(Ok(()))
                )
            {
                self.rollback_acks += 1;
            }
        }
        self.invalidate()
    }
    fn invalidate(&mut self) {
        self.local.rewind(0);
        self.valid = false;
        self.epoch = self.epoch.saturating_add(1);
        for p in &self.peers {
            p.conn.close(0u32.into(), b"epoch ended")
        }
    }
    pub async fn cancel(&mut self) -> Result<()> {
        let r = self.control(Op::Cancel).await;
        self.invalidate();
        r
    }
    pub async fn prefill(&mut self, ids: &[u8], chunk: usize) -> Result<Vec<f32>> {
        if !self.valid || ids.is_empty() || chunk == 0 || ids.len() > CTX - self.pos() {
            return Err("invalid prefill".into());
        }
        self.valid = false;
        let base = self.pos();
        let result = self.pipeline(ids, chunk).await;
        if result.is_err() {
            self.abort(base).await
        } else {
            self.valid = true;
            for &c in ids {
                self.sam.push(c)
            }
        }
        result
    }
    /// Diagonal pipeline with one outstanding credit per stage and ordered outputs.
    async fn pipeline(&mut self, ids: &[u8], chunk: usize) -> Result<Vec<f32>> {
        let mut batches = ids.chunks(chunk);
        let mut out = vec![];
        let mut first = None;
        let mut second = None;
        let (a, b) = self.peers.split_at_mut(1);
        while out.len() < ids.len() * V {
            let (last, mid, start) = tokio::try_join!(
                async {
                    if let Some(p) = b.first_mut() {
                        p.step(second.take(), false).await
                    } else {
                        Ok(None)
                    }
                },
                a[0].step(first.take(), false),
                async {
                    batches
                        .next()
                        .map(|ids| Ok((self.local.pos(), self.local.tokens(ids)?)))
                        .transpose()
                }
            )?;
            first = start;
            if b.is_empty() {
                if let Some((_, y)) = mid {
                    out.extend(y)
                }
            } else {
                second = mid;
                if let Some((_, y)) = last {
                    out.extend(y)
                }
            }
        }
        self.control(Op::Commit {
            accepted_count: ids.len(),
        })
        .await?;
        Ok(out)
    }
    /// The seed is the previous target winner. K guesses require K+1 input rows.
    pub async fn verify(&mut self, seed: u8, draft: &[u8]) -> Result<Burst> {
        if !self.valid || draft.len() > 32 || draft.len() >= CTX - self.pos() {
            return Err("invalid burst".into());
        }
        self.valid = false;
        let base = self.pos();
        let result = self.transaction(seed, draft).await;
        match &result {
            Err(_) => self.abort(base).await,
            Ok(b) => {
                self.valid = true;
                self.sam.push(seed);
                for &c in &draft[..b.accepted] {
                    self.sam.push(c)
                }
            }
        }
        result
    }
    pub async fn adaptive(&mut self, seed: u8) -> Result<Burst> {
        let t = Instant::now();
        let mut sam = std::mem::take(&mut self.sam);
        sam.push(seed);
        let proposal = sam.draft(self.planner.width().min(CTX.saturating_sub(self.pos() + 1)));
        let draft_ms = t.elapsed().as_secs_f64() * 1e3;
        let b = self.verify(seed, &proposal).await?;
        for &c in &proposal[..b.accepted] {
            sam.push(c)
        }
        self.sam = sam;
        if !proposal.is_empty() {
            self.planner.draft = 0.75 * self.planner.draft + 0.25 * draft_ms / proposal.len() as f64
        }
        Ok(b)
    }
    async fn transaction(&mut self, seed: u8, draft: &[u8]) -> Result<Burst> {
        let pos = self.pos();
        let ids = [&[seed], draft].concat();
        let t = Instant::now();
        let mut x = self.local.tokens(&ids)?;
        let mut times = [0.; 3];
        times[0] = t.elapsed().as_secs_f64() * 1e3 / ids.len() as f64;
        for (i, p) in self.peers.iter_mut().enumerate() {
            x = p.step(Some((pos, x)), true).await?.unwrap().1;
            times[i + 1] = p.compute;
        }
        let mut emitted = vec![];
        for row in x.as_chunks::<V>().0 {
            let c = winner(row);
            let i = emitted.len();
            emitted.push(c);
            if draft.get(i) != Some(&c) {
                break;
            }
        }
        let n = emitted.len();
        let accepted = n - 1;
        self.local.rewind(pos + n);
        self.control(Op::Commit { accepted_count: n }).await?;
        let elapsed = t.elapsed().as_secs_f64() * 1e3;
        let wire = self.planner.bytes_per_row as f64 * 0.008 / self.planner.mbps;
        let rtt = (elapsed - (times.iter().sum::<f64>() + wire) * ids.len() as f64).max(0.);
        self.planner.observe(
            rtt,
            times,
            accepted,
            draft.len().min(n),
            self.planner.draft * draft.len().min(n) as f64,
        );
        x.truncate(n * V);
        Ok(Burst {
            logits: x,
            emitted,
            accepted,
        })
    }
}

/// In-process demo with independently authenticated endpoints and real QUIC streams.
pub struct Lab {
    pub endpoints: Vec<Endpoint>,
    epoch: u64,
}
impl Lab {
    pub async fn new(count: usize, mode: &wire::Network) -> Result<Self> {
        if !(2..=3).contains(&count) {
            return Err("expected two or three endpoints".into());
        }
        let mut endpoints = vec![];
        for _ in 0..count {
            endpoints.push(wire::endpoint(mode).await?)
        }
        Ok(Self {
            endpoints,
            epoch: 0,
        })
    }
    pub async fn request(&mut self, codec: Codec, link: Link) -> Result<Mesh> {
        self.epoch += 1;
        let ep = &self.endpoints[0];
        let stride = L / self.endpoints.len();
        let mut addrs = vec![];
        for (i, worker) in self.endpoints.iter().enumerate().skip(1) {
            let peer = ep.id();
            addrs.push(worker.addr());
            let worker = worker.clone();
            tokio::spawn(async move {
                let _ = wire::serve(&worker, peer, i * stride..(i + 1) * stride).await;
            });
        }
        Mesh::connect(ep, &addrs, codec, link, self.epoch, self.epoch).await
    }
}

#[derive(Default, serde::Serialize)]
pub struct Transfer {
    pub raw: usize,
    pub encoded: usize,
    pub framed: usize,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub fetch_ms: f64,
}
impl Peer {
    async fn send_op(&mut self, op: Op, b: &[u8]) -> Result<(Header, usize)> {
        let h = Header {
            op,
            request_id: self.id,
            epoch: self.epoch,
            sequence: self.seq,
            payload_bytes: b.len(),
        };
        self.seq += 1;
        let n = timeout(DEADLINE, wire::write(&mut self.tx, &h, b)).await??;
        Ok((h, n))
    }
    pub(crate) async fn diagonal(
        &mut self,
        base: usize,
        x: Vec<f32>,
        last: bool,
    ) -> Result<(Vec<f32>, f64, usize)> {
        let width = self.input;
        let rows = x.len() / width;
        let mut sent = 0;
        let start = Instant::now();
        let mut key = None;
        for part in x.chunks(wire::LIMIT / 4 / width * width) {
            let b = self.codec.encode(part, width)?;
            let (h, n) = self.send_op(Op::Diagonal { base, rows, width }, &b).await?;
            key = Some(h.key());
            sent += n;
        }
        let (r, b, n) = timeout(
            DEADLINE,
            wire::read_for(&mut self.rx, Some((1, self.width))),
        )
        .await??;
        let Op::TileDone { pos, compute_ns } = r.op else {
            return Err("missing diagonal response".into());
        };
        if key != Some(r.key())
            || pos != base + rows
            || b.len() != if last { self.width * 4 } else { 0 }
        {
            return Err("invalid diagonal result".into());
        }
        let compute = Duration::from_nanos(compute_ns).min(start.elapsed());
        let bytes = sent + n + b.len();
        self.link.pace(start + compute, bytes).await;
        let y = if last {
            self.codec.decode(&b, self.width, self.width)?
        } else {
            vec![]
        };
        Ok((y, compute.as_secs_f64() * 1000., bytes))
    }

    pub(crate) async fn fetch(
        &mut self,
        shape: [usize; 5],
        codec: wire::KvCodec,
    ) -> Result<(model::engine::KvSlicePayload, Transfer)> {
        let t = Instant::now();
        let (h, framed) = self.send_op(Op::FetchKv { codec }, &[]).await?;
        receive_kv(
            &mut self.rx,
            shape,
            codec,
            h.key(),
            self.link,
            Some((t, framed)),
        )
        .await
    }

    pub(crate) async fn stream_kv(&mut self, codec: wire::KvCodec) -> Result<()> {
        self.send_op(Op::StreamKv { codec }, &[]).await?;
        Ok(())
    }

    pub(crate) fn receive_chunk(
        &self,
        shape: [usize; 5],
        base: usize,
        codec: wire::KvCodec,
    ) -> ChunkJob {
        let conn = self.conn.clone();
        let key = (self.id, self.epoch, base as u64);
        let link = self.link;
        tokio::spawn(async move {
            let mut rx = timeout(DEADLINE, conn.accept_uni()).await??;
            receive_kv(&mut rx, shape, codec, key, link, None).await
        })
    }
}

async fn receive_kv(
    rx: &mut RecvStream,
    shape: [usize; 5],
    codec: wire::KvCodec,
    key: (u64, u64, u64),
    link: Link,
    batch_request: Option<(Instant, usize)>,
) -> Result<(model::engine::KvSlicePayload, Transfer)> {
    let [start, end, positions, heads, dim] = shape;
    let raw = kv_size(shape)?;
    // On a dedicated return stream the sequence is the first token position.
    // Batch replies reuse the control sequence and always start at zero.
    let (start_pos, mut started, framed) = match batch_request {
        Some((t, bytes)) => (0, Some(t), bytes),
        None => (usize::try_from(key.2)?, None, 0),
    };
    let mut stats = Transfer {
        raw,
        framed,
        ..Default::default()
    };
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(raw)?;
    bytes.resize(raw, 0);
    let mut check = None;
    for (i, dst) in bytes.chunks_mut(wire::KV_FRAME).enumerate() {
        let (r, b, n) = timeout(DEADLINE, wire::read(rx)).await??;
        let t = *started.get_or_insert_with(Instant::now);
        if r.key() != key {
            return Err("wrong KV identity".into());
        }
        let Op::KvHandoff {
            offset,
            shape: s,
            codec: c,
            dtype,
            checksum,
            encode_ns,
        } = r.op
        else {
            return Err("missing KV".into());
        };
        if offset != i * wire::KV_FRAME
            || s != shape
            || c != codec
            || dtype != "F16"
            || check.replace(checksum).is_some_and(|old| old != checksum)
        {
            return Err("wrong KV metadata".into());
        }
        stats.encode_ms += encode_ns as f64 / 1e6;
        stats.encoded += b.len();
        stats.framed += b.len() + n;
        let d = Instant::now();
        codec.decode(&b, dst)?;
        stats.decode_ms += d.elapsed().as_secs_f64() * 1000.;
        link.pace(t, stats.framed).await;
    }

    Ok((
        model::engine::KvSlicePayload {
            start_pos,
            layers: start..end,
            positions,
            heads,
            dim,
            dtype: "F16".into(),
            checksum: check.ok_or("empty KV")?,
            bytes,
        },
        stats,
    ))
}

impl Link {
    async fn pace(&self, t: Instant, n: usize) {
        let mut delay = self.rtt;
        if self.mbps > 0 {
            delay += Duration::from_secs_f64(n as f64 * 8e-6 / self.mbps as f64)
        }
        if delay > t.elapsed() {
            sleep_until((t + delay).into()).await
        }
    }
}

impl Transfer {
    pub(crate) fn accumulate(&mut self, other: Self) {
        self.raw += other.raw;
        self.encoded += other.encoded;
        self.framed += other.framed;
        self.encode_ms += other.encode_ms;
        self.decode_ms += other.decode_ms;
    }
}

/// Fresh authenticated USB4/Thunderbolt streams, paired in the same order at
/// both ends. Each stripe gets an independent iroh stream for retries.
pub struct GroupLinks {
    pub direct: Vec<Option<crate::wire_group::Link>>,
    pub probe_budget: Duration,
}
impl GroupLinks {
    pub(crate) fn validate(&self) -> Result<()> {
        if !(1..=8).contains(&self.direct.len()) {
            return Err("expected 1..8 stripes".into());
        }
        Ok(())
    }
    pub(crate) async fn send(self, conn: &Connection, id: u64, bytes: &[u8]) -> Result<()> {
        use crate::wire_group::{Lane, WireGroup};
        self.validate()?;
        let mut lanes = Vec::new();
        for direct in self.direct {
            let (tx, mut rx) = timeout(DEADLINE, conn.accept_bi()).await??;
            let mut tag = [0; 8];
            timeout(DEADLINE, rx.read_exact(&mut tag)).await??;
            if tag != id.to_be_bytes() {
                return Err("wrong stripe identity".into());
            }
            lanes.push(Lane {
                direct,
                fallback: Box::new(tokio::io::join(rx, tx)),
            });
        }
        WireGroup::new(lanes)?
            .send(id, bytes, self.probe_budget)
            .await?;
        Ok(())
    }
}

impl Peer {
    pub(crate) async fn fetch_group(
        &mut self,
        shape: [usize; 5],
        links: GroupLinks,
    ) -> Result<(model::engine::KvSlicePayload, Transfer)> {
        use crate::wire_group::Receiver;
        use futures_util::future::join_all;
        use ring::rand::{SecureRandom, SystemRandom};
        links.validate()?;
        let [start, end, positions, heads, dim] = shape;
        let raw = kv_size(shape)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(raw)?;
        bytes.resize(raw, 0);
        let mut nonce = [0; 8];
        SystemRandom::new()
            .fill(&mut nonce)
            .map_err(|_| "transfer ID unavailable")?;
        let id = u64::from_be_bytes(nonce);
        let receiver = Receiver::new(id, &mut bytes)?;
        let (h, sent) = self
            .send_op(
                Op::FetchGroup {
                    id,
                    lanes: links.direct.len(),
                },
                &[],
            )
            .await?;
        let mut jobs = Vec::new();
        for direct in links.direct {
            let (mut tx, rx) = timeout(DEADLINE, self.conn.open_bi()).await??;
            timeout(DEADLINE, tx.write_all(&nonce)).await??;
            jobs.push(receiver.receive(Box::new(tokio::io::join(rx, tx))));
            if let Some(d) = direct {
                jobs.push(receiver.receive(d));
            }
        }
        // A broken direct stream is recoverable. Require both complete staging
        // and a positive sender receipt on the original authenticated RPC.
        let receipt = async {
            let (reply, _, n) = wire::read(&mut self.rx).await?;
            if reply.key() != h.key() {
                return Err("wrong transfer key".into());
            }
            match reply.op {
                Op::GroupDone { id: got, checksum } if got == id => {
                    Ok::<_, Box<dyn std::error::Error + Send + Sync>>((checksum, n))
                }
                _ => Err("missing transfer receipt".into()),
            }
        };
        let result = timeout(DEADLINE, async {
            tokio::try_join!(receipt, async {
                join_all(jobs).await;
                Ok(())
            })
        })
        .await;
        let (checksum, n) = match result {
            Ok(Ok((receipt, ()))) => receipt,
            other => {
                receiver.abort();
                return Err(format!("aborted KV transfer: {other:?}").into());
            }
        };
        receiver.finish()?;
        if model::weights::hash_bytes(&bytes) != checksum {
            return Err("KV checksum mismatch".into());
        }
        Ok((
            model::engine::KvSlicePayload {
                start_pos: 0,
                layers: start..end,
                positions,
                heads,
                dim,
                dtype: "F16".into(),
                bytes,
                checksum,
            },
            Transfer {
                raw,
                encoded: raw,
                framed: sent + n + raw,
                ..Default::default()
            },
        ))
    }
}

fn kv_size([start, end, positions, heads, dim]: [usize; 5]) -> Result<usize> {
    let raw = [
        end.checked_sub(start).ok_or("invalid KV layers")?,
        positions,
        heads,
        dim,
        4,
    ]
    .into_iter()
    .try_fold(1usize, usize::checked_mul)
    .filter(|&n| n > 0 && n <= 1 << 30)
    .ok_or("invalid KV size")?;
    if model::weights::mem_available_bytes().is_some_and(|n| n < 2 * raw as u64 + (1 << 30)) {
        return Err("insufficient handoff memory".into());
    }
    Ok(raw)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn grouped_return_retries_over_iroh_and_requires_receipt() -> Result<()> {
    use crate::wire_group::Link as Stream;
    for abort in [false, true] {
        let ep = wire::handoff_endpoint(&wire::Network::Local).await?;
        let remote = wire::handoff_endpoint(&wire::Network::Local).await?;
        let addr = remote.addr();
        let (a, b) = tokio::io::duplex(4096);
        let (broken, closed) = tokio::io::duplex(1);
        drop(closed);
        let links = |direct| GroupLinks {
            direct,
            probe_budget: Duration::from_secs(2),
        };
        let data: Vec<_> = (0..524288).map(|i| (i % 251) as u8).collect();
        let sender = async {
            let conn = remote.accept().await.unwrap().await?;
            let (mut tx, mut rx) = conn.accept_bi().await?;
            let (mut h, _, _) = wire::read(&mut rx).await?;
            h.op = Op::Ready;
            wire::write(&mut tx, &h, &[]).await?;
            let (mut h, _, _) = wire::read(&mut rx).await?;
            let Op::FetchGroup { id, lanes: 2 } = h.op else {
                panic!()
            };
            links(vec![Some(Box::new(a) as Stream), Some(Box::new(broken))])
                .send(&conn, id, &data)
                .await?;
            h.op = if abort {
                Op::Reject
            } else {
                Op::GroupDone {
                    id,
                    checksum: model::weights::hash_bytes(&data),
                }
            };
            wire::write(&mut tx, &h, &[]).await?;
            tx.finish()?;
            let _ = tx.stopped().await;
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
        };
        let receiver = async {
            let mut peer = Peer::prepare(
                &ep,
                addr,
                Plan::new(0..1, Codec::Fp32Raw),
                Link::default(),
                1,
                1,
                (7, 9),
            )
            .await?;
            let result = peer
                .fetch_group([0, 1, 1024, 1, 128], links(vec![Some(Box::new(b)), None]))
                .await;
            if abort {
                assert!(result.is_err())
            } else {
                assert_eq!(result?.0.bytes, data)
            }
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
        };
        timeout(DEADLINE, async { tokio::try_join!(sender, receiver) }).await??;
    }
    Ok(())
}
