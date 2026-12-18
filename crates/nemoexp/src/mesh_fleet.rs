//! Resident two-node Nano execution. Both peers open the same checkpoint.
//! Run Node::serve on B and Node::connect on A with matching fresh Link keys.
//! Only one verification window (up to eight positions) may be outstanding.
//! A lost connection discards the session. Reopen and replay the committed prefix.
use super::*;
use crate::{descriptor::Ffn, graph::Streams, weights::Files, KV_BYTES, RESERVE};
use oxe_mesh::nemo::{Frame::*, Link, Output};

use std::io;

#[derive(Clone, Copy, Debug)]
pub enum Mode {
    LayerSplit { split: usize },
    LatentExpertParallel { first_remote: usize },
}
use Mode::*;

fn rpc<T>(r: io::Result<T>) -> Result<T> {
    r.map_err(|e| e.to_string())
}
pub(crate) struct Remote {
    link: Link,
    first: usize,
}
impl Remote {
    // Send before invoking the mixer. Receive after local compute. For a batch
    // drain and dispatch subsequent requests concurrently to avoid socket stalls.
    pub(crate) fn evaluate(
        &mut self,
        b: usize,
        ids: &[usize],
        weights: &[f32],
        latent: &Batch,
        local: impl FnOnce(usize) -> (Batch, Batch),
    ) -> Result<(Batch, Batch)> {
        let first = self.first;
        let mut requests = latent.iter().enumerate().filter_map(|(i, x)| {
            let routes: Vec<_> = (10 * i..10 * i + 10)
                .filter(|&j| ids[j] >= first)
                .map(|j| (ids[j] as u32, weights[j]))
                .collect();
            let count = routes.len();
            (count != 0).then(|| {
                (
                    NemoLatentExpertReq {
                        block: b as u32,
                        routes,
                        latent: x.clone(),
                    },
                    count,
                )
            })
        });
        let Some((req, count)) = requests.next() else {
            return Ok(local(first));
        };
        rpc(self.link.send(req))?;
        let width = latent[0].len();
        let mut receive = || -> Result<Batch> {
            let mut result = vec![];
            let mut n = count;
            loop {
                match rpc(self.link.recv())? {
                    NemoLatentExpertResp(y) if y.len() == width * n => {
                        result.extend(y.chunks_exact(width).map(<[f32]>::to_vec))
                    }
                    _ => return Err("invalid expert reply".into()),
                }
                let Some((req, k)) = requests.next() else {
                    break;
                };
                rpc(self.link.send(req))?;
                n = k;
            }
            Ok(result)
        };
        let ((shared, mut rows), remote) = if latent.len() == 1 {
            (local(first), receive()?)
        } else {
            std::thread::scope(|scope| -> Result<_> {
                let job = scope.spawn(receive);
                Ok((
                    local(first),
                    job.join().map_err(|_| "expert transport failed")??,
                ))
            })?
        };
        for (dst, src) in rows.iter_mut().filter(|x| x.is_empty()).zip(remote) {
            *dst = src
        }
        Ok((shared, rows))
    }
}

pub struct Node {
    engine: Engine,
    mode: Mode,
    worker: bool,
}
impl Node {
    pub fn open(path: &Path, ctx: usize, available: u64, mode: Mode, worker: bool) -> Result<Self> {
        Self::load(
            path,
            ctx,
            available,
            mode,
            worker,
            NANO,
            weights::compact()?,
        )
    }
    pub(super) fn load(
        path: &Path,
        ctx: usize,
        available: u64,
        mode: Mode,
        worker: bool,
        s: Shape,
        compact: weights::DenseQuantMode,
    ) -> Result<Self> {
        if !(1..=1048576).contains(&ctx) {
            return Err("invalid context".into());
        }
        let (layers, ids) = match mode {
            LayerSplit { split } if (1..40).contains(&split) => {
                (if worker { split..41 } else { 0..split }, 0..s.experts)
            }
            LatentExpertParallel { first_remote: k } if (1..s.experts).contains(&k) => (
                if worker { 0..0 } else { 0..41 },
                if worker { k..s.experts } else { 0..k },
            ),
            _ => return Err("invalid Nano partition".into()),
        };
        let (files, desc) = Files::open(path)?;
        let meta = files.partition(&desc, s, false, compact, Some(layers.clone()))?;
        let slots = meta
            .blocks
            .iter()
            .map(|(_, w)| if w.experts.is_empty() { 0 } else { ids.len() })
            .sum::<usize>();
        let kv = if layers.is_empty() {
            0
        } else {
            ctx as u64 * KV_BYTES
        };
        let required = meta.bytes + kv + RESERVE + (slots * s.latent * s.hidden / 32 * 34) as u64;
        if available < required {
            return Err(format!("resident partition requires {required} bytes"));
        }
        drop(meta);
        let pool = pool(&[])?;
        let plan = pool
            .decode
            .install(|| files.partition(&desc, s, true, compact, Some(layers)))?;
        let engine = Engine::new(
            (plan, slots),
            s,
            ctx,
            INITIAL_DEPTH,
            pool,
            false,
            system_available,
        )?;
        let mut arena = engine.graph.shared.lock()?;
        for (b, (_, w)) in engine.graph.shared.plan.blocks.iter().enumerate() {
            if !w.experts.is_empty() {
                let jobs: Vec<_> = ids
                    .clone()
                    .map(|id| (b * s.experts + id, 0, w.experts[id].clone()))
                    .collect();
                arena.cache.preload(&jobs)?;
            }
        }
        drop(arena);
        Ok(Self {
            engine,
            mode,
            worker,
        })
    }
    pub fn connect(mut self, link: Link) -> Result<Fleet> {
        if self.worker {
            return Err("expected coordinator partition".into());
        }
        let stage = match self.mode {
            LayerSplit { split } => Some((link, split)),
            LatentExpertParallel { first_remote } => {
                self.engine.graph.remote = Some(Remote {
                    link,
                    first: first_remote,
                });
                None
            }
        };
        Ok(Fleet {
            engine: self.engine,
            stage,
            pending: None,
            valid: true,
        })
    }
    pub fn serve(mut self, mut link: Link) -> Result<()> {
        if !self.worker {
            return Err("expected worker partition".into());
        }
        let e = &mut self.engine;
        let s = e.graph.s;
        loop {
            match (self.mode, rpc(link.recv())?) {
                (_, Close) => return rpc(link.send(Ack)),
                (
                    LatentExpertParallel { first_remote },
                    NemoLatentExpertReq {
                        block,
                        routes,
                        latent,
                    },
                ) => {
                    let b = block as usize;
                    if b >= e.graph.shared.plan.blocks.len()
                        || e.graph.shared.plan.blocks[b].0.ffn != Ffn::Moe
                        || latent.len() != s.latent
                        || routes
                            .iter()
                            .any(|&(id, _)| !(first_remote..s.experts).contains(&(id as usize)))
                    {
                        return Err("invalid remote expert".into());
                    }
                    let rows: Batch = compute(e, |e, cache| {
                        let ids: Vec<_> = routes.iter().map(|&(id, _)| id as usize).collect();
                        Ok(crate::graph::fleet_routed(
                            cache,
                            b,
                            &ids,
                            &vec![latent],
                            e.graph.shared.plan.dense != weights::DenseQuantMode::Bf16,
                            &mut e.graph.stats,
                            first_remote..s.experts,
                        ))
                    })?;
                    rpc(link.send(NemoLatentExpertResp(rows.into_iter().flatten().collect())))?;
                }
                (LayerSplit { .. }, Draft { base, seed, depth })
                    if base as usize == e.tokens.len() =>
                {
                    e.check(&[seed])?;
                    let t = compute(e, |e, cache| {
                        e.propose(
                            cache,
                            seed,
                            &[],
                            (depth as usize).min(e.ctx - e.tokens.len() - 1),
                        )
                    })?;
                    rpc(link.send(Proposal(t)))?;
                }
                (
                    LayerSplit { split },
                    NemoStageBoundary {
                        output,
                        base,
                        split: cut,
                        tokens,
                        wide,
                    },
                ) if base as usize == e.tokens.len()
                    && cut as usize == split
                    && wide.len() == tokens.len() * 3 * s.d =>
                {
                    e.check(&tokens)?;
                    let mut streams = wide
                        .chunks_exact(3 * s.d)
                        .map(|row| std::array::from_fn(|i| row[i * s.d..][..s.d].to_vec()))
                        .collect();
                    let window = verify(e, tokens, &mut streams, split..40)?;
                    let (rows, ids) = project(e, &window.hidden, output)?;
                    if output == Output::Greedy {
                        rpc(link.send(Winners(ids)))?
                    }
                    for row in rows {
                        rpc(link.send(Logits(row)))?
                    }
                    let Decide { keep } = rpc(link.recv())? else {
                        return Err("expected decision".into());
                    };
                    settle(e, window, keep as usize)?;
                    rpc(link.send(Ack))?;
                }
                _ => return Err("unexpected Nano request".into()),
            }
        }
    }
}

// Fleet sessions reserve their full context on open. Acquire the shared
// cache before entering the persistent pool, as in single-node decoding.
pub(super) fn compute<T: Send>(
    e: &mut Engine,
    run: impl FnOnce(&mut Engine, &mut Cache) -> Result<T> + Send,
) -> Result<T> {
    let shared = e.shared();
    let mut arena = shared.lock()?;
    let cache = &mut arena.cache;
    shared.pool.install(|| run(e, cache))
}

struct Pending {
    tokens: Vec<u32>,
    journal: Journal,
    hidden: Batch,
}
fn verify(
    e: &mut Engine,
    tokens: Vec<u32>,
    streams: &mut Streams,
    layers: std::ops::Range<usize>,
) -> Result<Pending> {
    compute(e, |e, cache| {
        let mut journal = Journal::new();
        journal.resize_with(40, Vec::new);
        let last = layers.end == 40;
        e.graph.layers(
            cache,
            layers,
            streams,
            &mut e.scratch,
            &mut journal,
            Some(&e.bank),
        )?;
        let hidden = if last {
            e.graph.readout(streams)
        } else {
            vec![]
        };
        Ok(Pending {
            tokens,
            journal,
            hidden,
        })
    })
}
fn settle(e: &mut Engine, p: Pending, keep: usize) -> Result<()> {
    if keep > p.tokens.len() {
        return Err("invalid accepted length".into());
    }
    if keep < p.tokens.len() {
        e.truncate(e.tokens.len() + keep);
        replay(
            &e.graph.shared.plan,
            e.graph.s,
            &mut e.scratch,
            &e.bank,
            &p.journal,
            keep,
        );
    }
    if keep > 0 {
        std::mem::swap(&mut e.bank, &mut e.scratch);
    }
    if p.hidden.is_empty() {
        e.tokens.extend_from_slice(&p.tokens[..keep]);
    } else if keep > 0 {
        compute(e, |e, cache| {
            e.catch_up(cache, &p.tokens[..keep], &p.hidden)
        })?
    }
    Ok(())
}

fn project(e: &mut Engine, h: &Batch, output: Output) -> Result<(Batch, Vec<u32>)> {
    e.shared().pool.install(|| {
        Ok(match output {
            Output::None => (vec![], vec![]),
            Output::Last => (e.head(&vec![h.last().unwrap().clone()], false)?, vec![]),
            Output::All => (e.head(h, false)?, vec![]),
            Output::Greedy => (
                vec![],
                e.head(h, false)?.iter().map(|row| winner(row)).collect(),
            ),
        })
    })
}
pub struct Fleet {
    engine: Engine,
    stage: Option<(Link, usize)>,
    pending: Option<Pending>,
    valid: bool,
}
impl Fleet {
    pub fn tokens(&self) -> &[u32] {
        self.engine.tokens()
    }
    fn ready(&self) -> Result<()> {
        if !self.valid || self.pending.is_some() {
            return Err("inactive or pending Nano session".into());
        }
        Ok(())
    }
    /// Return the seed and up to three MTP candidates without advancing KV.
    pub fn propose(&mut self, seed: u32) -> Result<Vec<u32>> {
        self.ready()?;
        let e = &mut self.engine;
        e.check(&[seed])?;
        self.valid = false;
        let room = (e.ctx - e.tokens.len() - 1).min(3);
        let t = if let Some((link, _)) = &mut self.stage {
            rpc(link.send(Draft {
                base: e.tokens.len() as u32,
                seed,
                depth: room as u32,
            }))?;
            let Proposal(t) = rpc(link.recv())? else {
                return Err("expected proposal".into());
            };
            if t.first() != Some(&seed) || t.len() > room + 1 {
                return Err("invalid proposal".into());
            }
            e.check(&t)?;
            t
        } else {
            compute(e, |e, cache| e.propose(cache, seed, &[], room))?
        };
        self.valid = true;
        Ok(t)
    }
    /// Return strict logits for every position. Follow with commit, including
    /// commit(0) to discard the entire verification window.
    pub fn verify(&mut self, tokens: &[u32]) -> Result<Batch> {
        Ok(self.run(tokens, Output::All)?.0)
    }
    /// Verify a seed and draft, committing through the first mismatch.
    /// Returns the number of inputs kept and the next verified token.
    /// Only token IDs travel back from the final stage.
    pub fn greedy(&mut self, tokens: &[u32]) -> Result<(usize, u32)> {
        let (_, ids) = self.run(tokens, Output::Greedy)?;
        let keep = 1 + tokens[1..]
            .iter()
            .zip(&ids)
            .take_while(|(a, b)| a == b)
            .count();
        self.commit(keep)?;
        Ok((keep, ids[keep - 1]))
    }
    fn run(&mut self, tokens: &[u32], output: Output) -> Result<(Batch, Vec<u32>)> {
        self.ready()?;
        if tokens.len() > 8 {
            return Err("verification exceeds eight positions".into());
        }
        let e = &mut self.engine;
        e.check(tokens)?;
        self.valid = false;
        let mut streams = e.graph.embed(tokens)?;
        let end = self.stage.as_ref().map_or(40, |(_, split)| *split);
        let p = verify(e, tokens.to_vec(), &mut streams, 0..end)?;
        let rows = if let Some((link, split)) = &mut self.stage {
            rpc(link.send(NemoStageBoundary {
                output,
                base: e.tokens.len() as u32,
                split: *split as u32,
                tokens: tokens.to_vec(),
                wide: streams.into_iter().flatten().flatten().collect(),
            }))?;
            if output == Output::Greedy {
                match rpc(link.recv())? {
                    Winners(ids)
                        if ids.len() == tokens.len()
                            && ids.iter().all(|&id| (id as usize) < e.graph.s.vocab) =>
                    {
                        (vec![], ids)
                    }
                    _ => return Err("invalid target winners".into()),
                }
            } else {
                let mut rows = vec![];
                let count = if output == Output::All {
                    tokens.len()
                } else {
                    usize::from(output == Output::Last)
                };
                for _ in 0..count {
                    match rpc(link.recv())? {
                        Logits(row) if row.len() == e.graph.s.vocab => rows.push(row),
                        _ => return Err("invalid stage output".into()),
                    }
                }
                (rows, vec![])
            }
        } else {
            project(e, &p.hidden, output)?
        };
        self.pending = Some(p);
        self.valid = true;
        Ok(rows)
    }
    pub fn commit(&mut self, keep: usize) -> Result<()> {
        if !self.valid || self.pending.as_ref().is_none_or(|p| keep > p.tokens.len()) {
            return Err("invalid Nano decision".into());
        }
        self.valid = false;
        if let Some((link, _)) = &mut self.stage {
            rpc(link.send(Decide { keep: keep as u32 }))?;
            if rpc(link.recv())? != Ack {
                return Err("missing commit acknowledgement".into());
            }
        }
        settle(&mut self.engine, self.pending.take().unwrap(), keep)?;
        self.valid = true;
        Ok(())
    }
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Row> {
        self.engine.check(tokens)?;
        let mut last = vec![];
        let mut chunks = tokens.chunks(8);
        while let Some(chunk) = chunks.next() {
            if chunks.len() == 0 {
                last = self.run(chunk, Output::Last)?.0.pop().unwrap();
            } else {
                self.run(chunk, Output::None)?;
            }
            self.commit(chunk.len())?
        }
        Ok(last)
    }
    pub fn close(mut self) -> Result<()> {
        self.ready()?;
        let link = match &mut self.stage {
            Some((l, _)) => l,
            None => &mut self.engine.graph.remote.as_mut().unwrap().link,
        };
        rpc(link.send(Close))?;
        if rpc(link.recv())? != Ack {
            return Err("missing close acknowledgement".into());
        }
        Ok(())
    }
}
