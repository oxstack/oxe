//! Blocking, authenticated, ordered Nano RPC. Use one stream per inference
//! session. Use Link::direct for encrypted TCP. Run the QUIC
//! adapter on a blocking thread with a live multi-thread Tokio runtime.
use io::ErrorKind::InvalidData;
use ring::{
    aead, hmac,
    rand::{SecureRandom, SystemRandom},
};
use std::io::{self, Read, Write};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

mod direct;
pub use direct::Lan;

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
    Step,
}

// Body words, including the tag. Reserve the request header and ten
// (expert, weight) pairs per row even for the widest Nano latent.
const MAX_WORDS: usize = 262145;
/// Authenticated layout marker for the LayerSplit frame schema.
pub const STAGE_PROTOCOL: u32 = 0x4e530003;
pub const EXPERT_ROWS: usize = (MAX_WORDS - 3) / (20 + 768);
pub const EXPERT_VALUES: usize = MAX_WORDS - 1;

#[derive(Debug, PartialEq)]
pub struct CompactRow {
    pub values: [i8; 768],
    pub scales: [f32; 24],
}

impl CompactRow {
    fn valid(&self) -> bool {
        !self.values.contains(&i8::MIN) && self.scales.iter().all(|&s| s.is_finite() && s >= 0.)
    }
}

#[derive(Debug, PartialEq)]
pub enum Frame {
    Hello {
        compact: bool,
        probe: u64,
        partition: Vec<u32>,
    },
    NemoStageBoundary {
        output: Output,
        base: u32,
        split: u32,
        tokens: Vec<u32>,
        wide: Vec<f32>,
        embeddings: Vec<f32>,
    },
    Wave {
        id: u32,
        parent: u32,
        epoch: u32,
        base: u32,
        tokens: Vec<u32>,
        wide: Vec<f32>,
    },
    Resolve {
        id: u32,
        epoch: u32,
        keep: u32,
        promote: bool,
    },
    Decide {
        keep: u32,
    },
    Draft {
        base: u32,
        seed: u32,
        depth: u32,
        embedding: Vec<f32>,
    },
    Proposal(Vec<u32>),
    Logits(Vec<f32>),
    Winners {
        ids: Vec<u32>,
        proposal: Vec<u32>,
    },
    NeedRow(u32),
    Embedding(Vec<f32>),
    NemoLatentExpertReq {
        block: u32,
        routes: Vec<[(u32, f32); 10]>,
        latent: Vec<f32>,
    },
    CompactExpertReq {
        block: u32,
        routes: Vec<[(u32, f32); 10]>,
        latent: Vec<CompactRow>,
    },
    NemoLatentExpertResp(Vec<f32>),
    WideExperts {
        block: u32,
        rows: u32,
    },
    StagePrefill(u32),
    WholeBanks(u32),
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
fn valid_routes(row: &[(u32, f32); 10]) -> bool {
    row.iter().enumerate().all(|(i, &(id, p))| {
        id < 512 && (0.0..=3.16).contains(&p) && !row[..i].iter().any(|&(other, _)| other == id)
    })
}
// Send two BF16 values per word only when every low half is zero.
// Other checkpoint formats retain their entire expanded FP32 value.
fn put_rows(v: &mut Vec<u32>, rows: &[f32], n: usize) -> io::Result<()> {
    check(
        !rows.is_empty()
            && rows.len() <= 3072 * n
            && rows.len().is_multiple_of(n)
            && rows.iter().all(|x| x.is_finite()),
    )?;
    let packed = rows.len().is_multiple_of(2) && rows.iter().all(|x| x.to_bits() & 65535 == 0);
    v.push((rows.len() as u32) * 2 + u32::from(packed));
    if packed {
        v.extend(
            rows.as_chunks::<2>()
                .0
                .iter()
                .map(|x| x[0].to_bits() >> 16 | x[1].to_bits()),
        );
    } else {
        v.extend(rows.iter().map(|x| x.to_bits()));
    }
    Ok(())
}
fn get_rows(data: &[u32], n: usize) -> io::Result<(Vec<f32>, &[u32])> {
    let (&tag, data) = data.split_first().ok_or(InvalidData)?;
    let len = (tag >> 1) as usize;
    check(len > 0 && len <= 3072 * n && len.is_multiple_of(n))?;
    let packed = tag & 1 != 0;
    let words = if packed {
        check(len.is_multiple_of(2))?;
        len / 2
    } else {
        len
    };
    check(data.len() >= words)?;
    let (src, rest) = data.split_at(words);
    let rows: Vec<_> = if packed {
        src.iter()
            .flat_map(|&w| [f32::from_bits(w << 16), f32::from_bits(w & 0xffff0000)])
            .collect()
    } else {
        src.iter().copied().map(f32::from_bits).collect()
    };
    check(rows.iter().all(|x| x.is_finite()))?;
    Ok((rows, rest))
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
                embeddings,
            } => {
                check((1..=8).contains(&tokens.len()) && wide.len() <= tokens.len() * 9216)?;
                v.extend([1, *output as u32, *base, *split, tokens.len() as u32]);
                v.extend(tokens);
                put_rows(&mut v, embeddings, tokens.len())?;
                v.extend(wide.iter().map(|x| x.to_bits()));
            }
            Wave {
                id,
                parent,
                epoch,
                base,
                tokens,
                wide,
            } => {
                check(
                    (1..=8).contains(&tokens.len())
                        && !wide.is_empty()
                        && wide.len() <= 9216 * tokens.len(),
                )?;
                v.extend([18, *id, *parent, *epoch, *base, tokens.len() as u32]);
                v.extend(tokens);
                v.extend(wide.iter().map(|x| x.to_bits()));
            }
            Resolve {
                id,
                epoch,
                keep,
                promote,
            } => v.extend([19, *id, *epoch, *keep, u32::from(*promote)]),
            Decide { keep } => v.extend([2, *keep]),
            Draft {
                base,
                seed,
                depth,
                embedding,
            } => {
                check(*depth <= 3)?;
                v.extend([3, *base, *seed, *depth]);
                put_rows(&mut v, embedding, 1)?;
            }
            Proposal(t) => {
                check(t.len() <= 4)?;
                v.push(4);
                v.extend(t)
            }
            Hello {
                compact,
                probe,
                partition,
            } => {
                check(partition.len() <= 42)?;
                v.extend([11, *compact as u32, *probe as u32, (*probe >> 32) as u32]);
                v.extend(partition);
            }
            Logits(x) | NemoLatentExpertResp(x) => {
                let logits = matches!(self, Logits(_));
                check((1..=MAX_WORDS - 1).contains(&x.len()))?;
                v.push(if logits { 5 } else { 7 });
                v.extend(x.iter().map(|x| x.to_bits()))
            }
            NemoLatentExpertReq { block, routes, .. } | CompactExpertReq { block, routes, .. } => {
                let n = routes.len();
                check(
                    *block <= 40
                        && (1..=EXPERT_ROWS).contains(&n)
                        && routes.iter().all(valid_routes),
                )?;
                let compact = matches!(self, CompactExpertReq { .. });
                v.extend([if compact { 14 } else { 6 }, *block, n as u32]);
                for (id, p) in routes.iter().flatten() {
                    v.extend([*id, p.to_bits()]);
                }
                if let CompactExpertReq { latent, .. } = self {
                    check(latent.len() == n && latent.iter().all(CompactRow::valid))?;
                    for row in latent {
                        v.extend(
                            row.values
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|a| u32::from_le_bytes(a.map(|x| x as u8))),
                        );
                        v.extend(row.scales.map(f32::to_bits));
                    }
                } else if let NemoLatentExpertReq { latent, .. } = self {
                    check(
                        (n..=n * 768).contains(&latent.len())
                            && latent.len().is_multiple_of(n)
                            && latent.iter().all(|x| x.is_finite()),
                    )?;
                    v.extend(latent.iter().map(|x| x.to_bits()))
                }
            }
            Winners { ids, proposal } => {
                check((1..=8).contains(&ids.len()) && (1..=4).contains(&proposal.len()))?;
                v.extend([10, ids.len() as u32]);
                v.extend(ids);
                v.extend(proposal)
            }
            NeedRow(id) => v.extend([16, *id]),
            Embedding(row) => {
                v.push(17);
                put_rows(&mut v, row, 1)?;
            }
            WideExperts { block, rows } => {
                check(*block < 40 && (9..=4096).contains(rows))?;
                v.extend([13, *block, *rows]);
            }
            StagePrefill(n) => {
                check((9..=4096).contains(n))?;
                v.extend([15, *n]);
            }
            WholeBanks(n) => {
                check((1..=16).contains(n))?;
                v.extend([12, *n]);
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
            [1, out @ 0..=4, base, split, n, ref rest @ ..]
                if (1..40).contains(&split) && (1..=8).contains(&n) && base <= 1048576 - n =>
            {
                let n = n as usize;
                check(rest.len() > n)?;
                let (embeddings, wide) = get_rows(&rest[n..], n)?;
                check(wide.len() == embeddings.len() * 3)?;
                Ok(NemoStageBoundary {
                    output: [
                        Output::All,
                        Output::Last,
                        Output::Greedy,
                        Output::None,
                        Output::Step,
                    ][out as usize],
                    base,
                    split,
                    tokens: rest[..n].to_vec(),
                    wide: floats(wide)?,
                    embeddings,
                })
            }
            [2, keep @ 0..=8] => Ok(Decide { keep }),
            [3, base, seed, depth @ 0..=3, ref data @ ..] => {
                let (embedding, tail) = get_rows(data, 1)?;
                check(tail.is_empty())?;
                Ok(Draft {
                    base,
                    seed,
                    depth,
                    embedding,
                })
            }
            [4, ref t @ ..] if (1..=4).contains(&t.len()) => Ok(Proposal(t.to_vec())),
            [5, ref x @ ..] if x.len() <= 262144 => Ok(Logits(floats(x)?)),
            [11, c @ 0..=1, lo, hi, ref plan @ ..] if plan.len() <= 42 => Ok(Hello {
                compact: c == 1,
                probe: u64::from(lo) | (u64::from(hi) << 32),
                partition: plan.to_vec(),
            }),
            [tag @ (6 | 14), block @ 0..=40, n, ref rest @ ..]
                if (1..=EXPERT_ROWS).contains(&(n as usize)) =>
            {
                let n = n as usize;
                check((21 * n..=788 * n).contains(&rest.len()) && rest.len().is_multiple_of(n))?;
                let (pairs, x) = rest.split_at(20 * n);
                let mut routes = Vec::with_capacity(n);
                for row in pairs.as_chunks::<20>().0 {
                    let route =
                        std::array::from_fn(|i| (row[2 * i], f32::from_bits(row[2 * i + 1])));
                    check(valid_routes(&route))?;
                    routes.push(route);
                }
                if tag == 14 {
                    check(x.len() == n * 216)?;
                    let mut latent = Vec::with_capacity(n);
                    for words in x.as_chunks::<216>().0 {
                        let row = CompactRow {
                            values: std::array::from_fn(|i| {
                                words[i / 4].to_le_bytes()[i % 4] as i8
                            }),
                            scales: std::array::from_fn(|i| f32::from_bits(words[192 + i])),
                        };
                        check(row.valid())?;
                        latent.push(row);
                    }
                    return Ok(CompactExpertReq {
                        block,
                        routes,
                        latent,
                    });
                }
                Ok(NemoLatentExpertReq {
                    block,
                    routes,
                    latent: floats(x)?,
                })
            }
            [7, ref x @ ..] if x.len() <= EXPERT_VALUES => Ok(NemoLatentExpertResp(floats(x)?)),
            [13, block @ 0..=39, rows @ 9..=4096] => Ok(WideExperts { block, rows }),
            [15, n @ 9..=4096] => Ok(StagePrefill(n)),
            [12, n @ 1..=16] => Ok(WholeBanks(n)),
            [18, id, parent, epoch, base, n @ 1..=8, ref data @ ..]
                if base <= 1048576 - n
                    && data.len() > n as usize
                    && data.len() <= 9217 * n as usize =>
            {
                let (tokens, wide) = data.split_at(n as usize);
                Ok(Wave {
                    id,
                    parent,
                    epoch,
                    base,
                    tokens: tokens.to_vec(),
                    wide: floats(wide)?,
                })
            }
            [19, id, epoch, keep @ 1..=8, promote @ 0..=1] => Ok(Resolve {
                id,
                epoch,
                keep,
                promote: promote == 1,
            }),
            [8] => Ok(Ack),
            [9] => Ok(Close),
            [10, n @ 1..=8, ref t @ ..]
                if (1..=4).contains(&t.len().saturating_sub(n as usize)) =>
            {
                Ok(Winners {
                    ids: t[..n as usize].to_vec(),
                    proposal: t[n as usize..].to_vec(),
                })
            }
            [16, id] => Ok(NeedRow(id)),
            [17, ref data @ ..] => {
                let (row, tail) = get_rows(data, 1)?;
                check(tail.is_empty())?;
                Ok(Embedding(row))
            }
            _ => Err(InvalidData.into()),
        }
    }
}

// Direction and checked sequence are unique under each handshake key.
fn nonce(header: &[u8]) -> aead::Nonce {
    let mut value = [0; 12];
    value[3..].copy_from_slice(&header[4..13]);
    aead::Nonce::assume_unique_for_key(value)
}

/// Both directions share a monotonically increasing sequence. A decision
/// always refers to the sole outstanding boundary on this stream.
pub struct Link {
    io: io::BufReader<Box<dyn Duplex>>,
    established: bool,
    direct: bool,
    fast_link: bool,
    rtt_us: Option<u64>,
    cipher: Option<aead::LessSafeKey>,
    deadline: Option<direct::Deadline>,
    key: hmac::Key,
    seq: u64,
    worker: bool,
}
impl Link {
    /// Supply a fresh secret per stream bound to the checkpoint and partition.
    /// Never reuse a session key. Drop the stream on any error.
    /// This v2 codec authenticates only. Use an encrypted transport such
    /// as Quic here, or use Link::direct for a raw TCP socket.
    pub fn new(io: impl Duplex + 'static, key: [u8; 32], worker: bool) -> Self {
        Self {
            io: io::BufReader::with_capacity(32768, Box::new(io)),
            established: false,
            direct: false,
            fast_link: false,
            rtt_us: None,
            cipher: None,
            deadline: None,
            key: hmac::Key::new(hmac::HMAC_SHA256, &key),
            seq: 0,
            worker,
        }
    }
    // Derive a fresh frame key from both peers' challenges. Client writes
    // first so QUIC exposes the stream before the server tries to reply.
    fn establish(&mut self) -> io::Result<()> {
        if self.established {
            return Ok(());
        }
        let mut nonces = [0u8; 64];
        let (client, server) = nonces.split_at_mut(32);
        let (mine, theirs) = if self.worker {
            (server, client)
        } else {
            (client, server)
        };
        SystemRandom::new()
            .fill(mine)
            .map_err(|_| io::Error::other("Nano nonce generation failed"))?;
        if self.worker {
            self.io.read_exact(theirs)?;
        }
        self.io.get_mut().write_all(mine)?;
        self.io.get_mut().flush()?;
        if !self.worker {
            self.io.read_exact(theirs)?;
        }
        let mut mac = hmac::Context::with_key(&self.key);
        if self.direct {
            mac.update(b"Nano TCP v3 AES-256-GCM");
            mac.update(&nonces);
            let key = aead::UnboundKey::new(&aead::AES_256_GCM, mac.sign().as_ref())
                .map_err(|_| InvalidData)?;
            self.cipher = Some(aead::LessSafeKey::new(key));
        } else {
            mac.update(b"Nano RPC v2 session");
            mac.update(&nonces);
            self.key = hmac::Key::new(hmac::HMAC_SHA256, mac.sign().as_ref());
        }
        self.established = true;
        Ok(())
    }
    pub fn handshake(&mut self, compact: bool, probe: u64, partition: Vec<u32>) -> io::Result<()> {
        check(self.seq == if self.direct { 2 } else { 0 })?;
        let hello = Hello {
            compact,
            probe,
            partition: partition.clone(),
        };
        // Time one layout round trip, excluding the initial nonce exchange.
        self.establish()?;
        let start = std::time::Instant::now();
        let peer = if self.worker {
            let f = self.recv()?;
            self.send(hello)?;
            f
        } else {
            self.send(hello)?;
            self.recv()?
        };
        if !self.worker {
            self.rtt_us = Some(start.elapsed().as_micros() as u64);
        }
        let Hello {
            compact: c,
            probe: p,
            partition: plan,
        } = peer
        else {
            return Err(InvalidData.into());
        };
        for (ok, msg) in [
            (c == compact, "Nano dense_quant mismatch"),
            (p == probe, "Nano libm probe mismatch"),
            (plan == partition, "Nano partition or context mismatch"),
        ] {
            if !ok {
                return Err(io::Error::new(InvalidData, msg));
            }
        }
        Ok(())
    }
    fn header(&mut self, worker: bool, n: usize) -> io::Result<[u8; 17]> {
        self.seq = self.seq.checked_add(1).ok_or(InvalidData)?;
        let mut h = [0; 17];
        h[..4].copy_from_slice(b"NEM\x02");
        if self.direct {
            h[3] = 3;
        }
        h[4] = worker as u8;
        h[5..13].copy_from_slice(&self.seq.to_le_bytes());
        h[13..].copy_from_slice(&(n as u32).to_le_bytes());
        Ok(h)
    }
    pub fn send(&mut self, f: Frame) -> io::Result<()> {
        let words = f.encode()?;
        check(words.len() <= MAX_WORDS)?;
        if let Some(d) = &self.deadline {
            d.reset();
        }
        self.establish()?;
        let mut data = Vec::with_capacity(17 + 4 * words.len() + 32);
        data.extend(self.header(self.worker, words.len())?);
        for w in words {
            data.extend(w.to_le_bytes())
        }
        if let Some(cipher) = &self.cipher {
            let (header, body) = data.split_at_mut(17);
            let tag = cipher
                .seal_in_place_separate_tag(nonce(header), aead::Aad::from(&*header), body)
                .map_err(|_| InvalidData)?;
            data.extend_from_slice(tag.as_ref());
        } else {
            data.extend_from_slice(hmac::sign(&self.key, &data).as_ref());
        }
        self.io.get_mut().write_all(&data)?;
        self.io.get_mut().flush()
    }
    pub fn recv(&mut self) -> io::Result<Frame> {
        if let Some(d) = &self.deadline {
            d.reset();
        }
        self.establish()?;
        let mut h = [0; 17];
        self.io.read_exact(&mut h)?;
        let n = u32::from_le_bytes(h[13..].try_into().unwrap()) as usize;
        check((1..=MAX_WORDS).contains(&n) && self.header(!self.worker, n)? == h)?;
        let end = 17 + 4 * n;
        let len = end
            + if self.direct {
                aead::AES_256_GCM.tag_len()
            } else {
                32
            };
        let mut data = Vec::with_capacity(len);
        data.extend(h);
        data.resize(len, 0);
        self.io.read_exact(&mut data[17..])?;
        if let Some(cipher) = &self.cipher {
            cipher
                .open_in_place(nonce(&h), aead::Aad::from(h), &mut data[17..])
                .map_err(|_| InvalidData)?;
        } else {
            hmac::verify(&self.key, &data[..end], &data[end..]).map_err(|_| InvalidData)?;
        }
        Frame::decode(
            &data[17..end]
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
    fn consecutive_stage_windows_preserve_float_bits() -> io::Result<()> {
        let (client, server) = UnixStream::pair()?;
        let mut a = Link::new(client, [7; 32], false);
        let mut b = Link::new(server, [7; 32], true);
        let worker = std::thread::spawn(move || -> io::Result<()> {
            for base in 0..4 {
                let NemoStageBoundary {
                    base: pos, wide, ..
                } = b.recv()?
                else {
                    panic!()
                };
                assert_eq!(pos, base);
                assert_eq!(wide.len(), 9216);
                assert!(wide.iter().all(|x| x.to_bits() == 0x80000000 + base));
                b.send(Winners {
                    ids: vec![base + 1],
                    proposal: vec![base + 1],
                })?;
            }
            Ok(())
        });
        for base in 0..4 {
            a.send(NemoStageBoundary {
                output: Output::Greedy,
                base,
                split: 20,
                tokens: vec![base],
                embeddings: vec![1.; 3072],
                wide: vec![f32::from_bits(0x80000000 + base); 9216],
            })?;
            assert_eq!(
                a.recv()?,
                Winners {
                    ids: vec![base + 1],
                    proposal: vec![base + 1]
                }
            );
        }
        worker.join().unwrap()
    }

    #[test]
    fn authenticated_sizes_and_rejection() -> io::Result<()> {
        let (tx, mut rx) = UnixStream::pair()?;
        let mut link = Link::new(tx, [1; 32], false);
        let req = NemoLatentExpertReq {
            block: 17,
            routes: vec![std::array::from_fn(|i| (511 - i as u32, 0.5))],
            latent: vec![-0.; 768],
        };
        let stage = NemoStageBoundary {
            output: Output::All,
            base: 65536,
            split: 20,
            tokens: vec![2],
            wide: vec![1.; 9216],
            embeddings: vec![-0.; 3072],
        };
        assert_eq!(stage.encode()?.len() * 4, 36864 + 6144 + 28);
        for f in [
            stage,
            StagePrefill(64),
            Embedding(vec![1.234567, -0.]),
            NeedRow(7),
            Draft {
                base: 7,
                seed: 12,
                depth: 3,
                embedding: vec![1., -2.],
            },
            Winners {
                ids: vec![2, 3],
                proposal: vec![3, 4],
            },
        ] {
            let words = f.encode()?;
            assert_eq!(Frame::decode(&words)?, f);
            assert!(Frame::decode(&words[..1]).is_err());
        }
        for bad in [
            &[17, 5, 0x7f800000][..],
            &[17, 3],
            &[17, 6146],
            &[10, 2, 1, 2],
        ] {
            assert!(Frame::decode(bad).is_err());
        }
        assert_eq!(req.encode()?.len() * 4, 3072 + 92);
        // Isolate framing from the challenge exchange in this byte-level test.
        link.established = true;
        link.send(req)?;
        drop(link);
        let mut bytes = vec![];
        rx.read_to_end(&mut bytes)?;
        let reader = |b: Vec<u8>| {
            let mut l = Link::new(Cursor::new(b), [1; 32], true);
            l.established = true;
            l
        };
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
            &[12, 0],
            &[12, 17],
            &[13, 40, 64],
            &[13, 0, 4097],
            &[13, 0, 8],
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
    #[test]
    fn handshake_rejects_mismatched_dense_quant_and_libm() -> io::Result<()> {
        for (compact, probe, reason) in [(true, 42, "dense_quant"), (false, 43, "libm")] {
            let (a, b) = UnixStream::pair()?;
            let peer = std::thread::spawn(move || {
                Link::new(b, [3; 32], true).handshake(compact, probe, vec![20])
            });
            let client = Link::new(a, [3; 32], false).handshake(false, 42, vec![20]);
            for result in [client, peer.join().unwrap()] {
                assert!(result.unwrap_err().to_string().contains(reason));
            }
        }
        Ok(())
    }

    #[test]
    fn session_rejects_replayed_frame() -> io::Result<()> {
        let (a, mut b) = UnixStream::pair()?;
        let client = std::thread::spawn(move || Link::new(a, [9; 32], false).send(Close));
        let mut nonce = [0; 32];
        b.read_exact(&mut nonce)?;
        b.write_all(&[0; 32])?;
        let mut frame = vec![];
        b.read_to_end(&mut frame)?;
        client.join().unwrap()?;
        assert_eq!(frame.len(), 53);
        let (mut a, b) = UnixStream::pair()?;
        a.write_all(&nonce)?;
        a.write_all(&frame)?;
        assert_eq!(
            Link::new(b, [9; 32], true).recv().unwrap_err().kind(),
            InvalidData
        );
        Ok(())
    }

    #[test]
    fn authenticated_expert_wire_sizes() -> io::Result<()> {
        fn measure(frame: Frame) -> io::Result<usize> {
            let (a, mut b) = UnixStream::pair()?;
            let reader = std::thread::spawn(move || io::copy(&mut b, &mut io::sink()));
            let mut link = Link::new(a, [5; 32], false);
            link.established = true;
            link.send(frame)?;
            drop(link);
            Ok(reader.join().unwrap()? as usize)
        }
        for n in [1, 2, 4, 8] {
            let req = measure(NemoLatentExpertReq {
                block: 7,
                routes: vec![std::array::from_fn(|i| (204 + i as u32, 0.25)); n],
                latent: vec![0.; n * 768],
            })?;
            let compact = measure(CompactExpertReq {
                block: 7,
                routes: vec![std::array::from_fn(|i| (204 + i as u32, 0.25)); n],
                latent: (0..n)
                    .map(|_| CompactRow {
                        values: [-127; 768],
                        scales: [0.125; 24],
                    })
                    .collect(),
            })?;
            assert_eq!(compact, 61 + 944 * n);
            let whole = measure(NemoLatentExpertResp(vec![1.; 768 * n]))?;
            let split = measure(NemoLatentExpertResp(vec![1.; 768 * 6 * n]))?;
            println!("B={n} request={req} whole={whole} split(6)={split}");
            assert_eq!(
                (req, whole, split),
                (61 + 3152 * n, 53 + 3072 * n, 53 + 18432 * n)
            );
        }
        Ok(())
    }

    #[test]
    fn compact_layout_and_invalid_rows() -> io::Result<()> {
        let frame = CompactExpertReq {
            block: 3,
            routes: vec![std::array::from_fn(|i| (i as u32, 0.1))],
            latent: vec![CompactRow {
                values: std::array::from_fn(|i| ((i % 255) as i16 - 127) as i8),
                scales: std::array::from_fn(|i| f32::from_bits(1 + i as u32)),
            }],
        };
        let mut words = frame.encode()?;
        assert_eq!(words[23].to_le_bytes(), [129, 130, 131, 132]);
        assert_eq!(words[23 + 192], 1);
        assert_eq!(Frame::decode(&words)?, frame);
        assert!(Frame::decode(&words[..words.len() - 1]).is_err());
        for bad in [f32::NAN, f32::INFINITY, -1.] {
            words[23 + 192] = bad.to_bits();
            assert!(Frame::decode(&words).is_err());
        }
        words[23 + 192] = 1;
        words[23] = 128;
        assert!(Frame::decode(&words).is_err());
        Ok(())
    }

    #[test]
    fn frame_rejects_duplicate_expert_ids_or_nonfinite_weights() -> io::Result<()> {
        let route = std::array::from_fn(|i| (i as u32, 0.25));
        let request = |n| NemoLatentExpertReq {
            block: 7,
            routes: vec![route; n],
            latent: vec![0.; 768 * n],
        };
        for n in [1, 2, 4, 8] {
            let words = request(n).encode()?;
            assert_eq!(words.len() * 4, 12 + 3152 * n);
            assert_eq!(Frame::decode(&words)?, request(n));
            for rows in [1, 6, 10] {
                let reply = NemoLatentExpertResp(vec![1.; 768 * rows * n]);
                assert_eq!(reply.encode()?.len() * 4, 4 + 3072 * rows * n);
            }
            for (index, value) in [
                (3, 1),
                (3, 512),
                (4, f32::NAN.to_bits()),
                (4, f32::INFINITY.to_bits()),
                (2, 0),
                (2, EXPERT_ROWS as u32 + 1),
            ] {
                let mut bad = words.clone();
                bad[index] = value;
                assert!(Frame::decode(&bad).is_err());
            }
        }
        let full = request(EXPERT_ROWS).encode()?;
        assert!(full.len() <= MAX_WORDS);
        assert_eq!(Frame::decode(&full)?, request(EXPERT_ROWS));
        assert!(NemoLatentExpertResp(vec![0.; EXPERT_VALUES + 1])
            .encode()
            .is_err());
        for n in [0, EXPERT_ROWS + 1] {
            assert!(request(n).encode().is_err());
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
