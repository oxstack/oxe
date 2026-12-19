//! Resident two-node Nano execution. Both peers open the same checkpoint.
//! Run Node::serve on B and Node::connect on A with matching fresh Link keys.
//! Only one verification window (up to eight positions) may be outstanding.
//! A lost connection discards the session. Reconnect and replay the committed prefix.
use super::*;
use crate::{
    descriptor::Ffn,
    graph::{fleet_routed as routed, weighted_routed_sum, Streams},
    weights::Files,
    KV_BYTES, RESERVE,
};
use oxe_mesh::nemo::{Frame::*, Link, Output};
use std::io;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertOwnership {
    Local,
    RemoteWholeLayer,
    SplitAt(usize),
}
use ExpertOwnership::*;

/// Indexed by trunk block (0..40) and MTP (40). Only MoE entries own experts.
#[derive(Clone, Debug)]
pub struct FleetPlan(pub [ExpertOwnership; 41]);
impl Default for FleetPlan {
    fn default() -> Self {
        Self([SplitAt(208); 41])
    }
}
impl FleetPlan {
    fn cut(&self, b: usize, n: usize) -> usize {
        match self.0[b] {
            Local => n,
            RemoteWholeLayer => 0,
            SplitAt(k) => k,
        }
    }
}
#[derive(Clone, Debug, Default)]
pub enum Mode {
    LayerSplit {
        split: usize,
    },
    LatentExpertParallel {
        first_remote: usize,
    },
    Planned(Arc<FleetPlan>),
    #[default]
    FromEnv,
}
use self::Mode::*;

fn env_plan(desc: &crate::descriptor::Descriptor) -> Result<FleetPlan> {
    let value = match std::env::var("OXE_NEMO_FLEET_OWNERSHIP") {
        Ok(v) => v,
        Err(std::env::VarError::NotPresent) => return Ok(FleetPlan::default()),
        Err(e) => return Err(e.to_string()),
    };
    let invalid = "expected split:K or whole:N for OXE_NEMO_FLEET_OWNERSHIP";
    let (mode, n) = value.split_once(':').ok_or(invalid)?;
    let n = n.parse::<usize>().map_err(|_| invalid)?;
    match mode {
        "split" => Ok(FleetPlan([SplitAt(n); 41])),
        "whole" if (1..=16).contains(&n) => {
            let mut plan = FleetPlan([Local; 41]);
            for (i, _) in desc
                .trunk
                .iter()
                .enumerate()
                .filter(|(_, b)| b.ffn == Ffn::Moe)
                .take(n)
            {
                plan.0[i] = RemoteWholeLayer;
            }
            Ok(plan)
        }
        _ => Err(invalid.into()),
    }
}

fn libm_probe() -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for x in std::hint::black_box([0.125f32, 0.713, 1.31, 3.16]) {
        for v in [x.tanh(), (-x).exp(), x.sqrt()] {
            hash = (hash ^ u64::from(v.to_bits())).wrapping_mul(0x100000001b3);
        }
    }
    hash
}

#[cfg(target_os = "linux")]
fn live_budget() -> Result<u64> {
    use std::fs::read_to_string;
    let available = system_available().ok_or("cannot read MemAvailable")?;
    let groups = rpc(read_to_string("/proc/self/cgroup"))?;
    if let Some(group) = groups.lines().find_map(|l| l.strip_prefix("0::/")) {
        return cgroup_budget(Path::new("/sys/fs/cgroup"), group, available);
    }
    Ok(available)
}

#[cfg(target_os = "linux")]
fn cgroup_budget(root: &Path, group: &str, mut available: u64) -> Result<u64> {
    use std::fs::read_to_string;
    if group.split('/').any(|part| part == "..") || group.starts_with('/') {
        return Err("invalid Nano cgroup path".into());
    }
    let path = root.join(group);
    for dir in path.ancestors().take_while(|d| d.starts_with(root)) {
        let limit = match read_to_string(dir.join("memory.max")) {
            Ok(s) => s,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e.to_string()),
        };
        if limit.trim() == "max" {
            continue;
        }
        let bytes = |s: &str| {
            s.trim()
                .parse::<u64>()
                .map_err(|_| "invalid cgroup memory counter")
        };
        let used = rpc(read_to_string(dir.join("memory.current")))?;
        available = available.min(bytes(&limit)?.saturating_sub(bytes(&used)?));
    }
    Ok(available)
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn admission_respects_parent_and_leaf_headroom() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let leaf = root.join("worker");
    std::fs::create_dir(&leaf).unwrap();
    let budget = |cap| cgroup_budget(root, "worker", cap).unwrap();
    std::fs::write(root.join("memory.max"), "1000").unwrap();
    std::fs::write(root.join("memory.current"), "700").unwrap();
    std::fs::write(leaf.join("memory.max"), "max").unwrap();
    assert_eq!(budget(900), 300);
    assert_eq!(budget(200), 200);
    std::fs::write(leaf.join("memory.max"), "500").unwrap();
    std::fs::write(leaf.join("memory.current"), "550").unwrap();
    assert_eq!(budget(900), 0);
}
#[cfg(not(target_os = "linux"))]
fn live_budget() -> Result<u64> {
    Ok(u64::MAX)
}

fn rpc<T>(r: io::Result<T>) -> Result<T> {
    r.map_err(|e| e.to_string())
}
pub(crate) struct Remote {
    link: Link,
    plan: Arc<FleetPlan>,
    experts: usize,
}
impl Remote {
    pub(crate) fn evaluate(
        &mut self,
        b: usize,
        ids: &[usize],
        weights: &[f32],
        latent: &Batch,
        local: impl FnOnce(usize) -> (Batch, Batch),
    ) -> Result<(Batch, Batch)> {
        let first = self.plan.cut(b, self.experts);
        let count = ids.iter().filter(|&&id| id >= first).count();
        if count == 0 {
            let (shared, rows) = local(first);
            return Ok((shared, weighted_routed_sum(rows, weights)));
        }
        let routes = (0..latent.len())
            .map(|i| {
                std::array::from_fn(|j| {
                    let k = 10 * i + j;
                    (ids[k] as u32, weights[k])
                })
            })
            .collect();
        rpc(self.link.send(NemoLatentExpertReq {
            block: b as u32,
            routes,
            latent: latent.iter().flatten().copied().collect(),
        }))?;
        let (shared, mut rows) = local(first);
        let width = latent[0].len();
        let expected = if first == 0 { latent.len() } else { count };
        let y = match rpc(self.link.recv())? {
            NemoLatentExpertResp(y) if y.len() == width * expected => y,
            _ => return Err("invalid expert reply".into()),
        };
        let remote = y.chunks_exact(width).map(<[f32]>::to_vec);
        let sum = if first == 0 {
            remote.collect()
        } else {
            for (dst, src) in rows.iter_mut().filter(|x| x.is_empty()).zip(remote) {
                *dst = src;
            }
            weighted_routed_sum(rows, weights)
        };
        Ok((shared, sum))
    }
}

pub struct Node {
    engine: Engine,
    split: Option<usize>,
    plan: Arc<FleetPlan>,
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
        let (files, desc) = Files::open(path)?;
        let (split, plan) = match mode {
            LayerSplit { split } if (1..40).contains(&split) => {
                (Some(split), Arc::new(FleetPlan([Local; 41])))
            }
            LayerSplit { .. } => return Err("invalid Nano partition".into()),
            Planned(plan) => (None, plan),
            FromEnv => (None, Arc::new(env_plan(&desc)?)),
            LatentExpertParallel { first_remote } => {
                (None, Arc::new(FleetPlan([SplitAt(first_remote); 41])))
            }
        };
        if plan
            .0
            .iter()
            .any(|o| matches!(o, SplitAt(k) if !(1..s.experts).contains(k)))
        {
            return Err("invalid Nano expert cut".into());
        }
        // An empty range tells partition() to omit the entire dense graph.
        let layers = match (worker, split) {
            (true, Some(k)) => k..41,
            (false, Some(k)) => 0..k,
            (true, None) => 0..0,
            (false, None) => 0..41,
        };
        let meta = files.partition(&desc, s, false, compact, Some(layers.clone()))?;
        let ids = |b| {
            let cut = plan.cut(b, s.experts);
            if worker && split.is_none() {
                cut..s.experts
            } else {
                0..cut
            }
        };
        let mut slots = 0;
        let mut banks = 0;
        for (b, (_, w)) in meta.blocks.iter().enumerate() {
            if !w.experts.is_empty() {
                slots += ids(b).len();
                banks += usize::from(plan.0[b] == RemoteWholeLayer);
            }
        }
        if banks > 16 {
            return Err("worker exceeds 16 whole expert banks".into());
        }
        let kv = if layers.is_empty() {
            0
        } else {
            ctx as u64 * KV_BYTES
        };
        let required = meta.bytes + kv + RESERVE + (slots * s.latent * s.hidden / 32 * 34) as u64;
        let available = available.min(live_budget()?);
        if available < required {
            return Err(format!(
                "resident partition requires {required} bytes, available {available}"
            ));
        }
        drop(meta);
        let pool = pool(&[])?;
        let loaded = pool
            .decode
            .install(|| files.partition(&desc, s, true, compact, Some(layers)))?;
        let engine = Engine::new(
            (loaded, slots),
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
                let jobs: Vec<_> = ids(b)
                    .map(|id| (b * s.experts + id, 0, w.experts[id].clone()))
                    .collect();
                arena.cache.preload(&jobs)?;
            }
        }
        drop(arena);
        Ok(Self {
            engine,
            split,
            plan,
            worker,
        })
    }
    fn handshake(&self, link: &mut Link) -> Result<()> {
        let mut layout = vec![self.engine.ctx as u32];
        if let Some(split) = self.split {
            layout.push(split as u32)
        } else {
            layout.extend(
                self.engine
                    .graph
                    .shared
                    .plan
                    .blocks
                    .iter()
                    .enumerate()
                    .filter(|(_, (block, _))| block.ffn == Ffn::Moe)
                    .map(|(b, _)| self.plan.cut(b, self.engine.graph.s.experts) as u32),
            );
        }
        // The original compact bit distinguishes BF16 from Q8. Bind
        // rotated variants to their exact quantization policy as well.
        use weights::DenseQuantMode::*;
        match self.engine.graph.shared.plan.dense {
            Bf16 | Q8 => {}
            Q4Had => layout.push(2),
            Q4HadAgg => layout.push(3),
            Q4HadHead => layout.push(4),
            Q45Had => layout.push(5),
            Q4HadK => layout.push(6),
            Q45HadV => layout.push(7),
        }
        rpc(link.handshake(
            self.engine.graph.shared.plan.dense != weights::DenseQuantMode::Bf16,
            libm_probe(),
            layout,
        ))
    }
    pub fn connect(&mut self, mut link: Link) -> Result<Fleet<'_>> {
        if self.worker {
            return Err("expected coordinator partition".into());
        }
        self.handshake(&mut link)?;
        let stage = if let Some(split) = self.split {
            Some((link, split))
        } else {
            self.engine.graph.remote = Some(Remote {
                link,
                plan: self.plan.clone(),
                experts: self.engine.graph.s.experts,
            });
            None
        };
        Ok(Fleet {
            engine: &mut self.engine,
            stage,
            pending: None,
            valid: true,
        })
    }
    pub fn serve(&mut self, mut link: Link) -> Result<()> {
        if !self.worker {
            return Err("expected worker partition".into());
        }
        self.handshake(&mut link)?;
        let result = self.session(link);
        self.engine.reset();
        result
    }
    fn session(&mut self, mut link: Link) -> Result<()> {
        let e = &mut self.engine;
        let s = e.graph.s;
        loop {
            match (self.split, rpc(link.recv())?) {
                (_, Close) => return rpc(link.send(Ack)),
                (
                    None,
                    NemoLatentExpertReq {
                        block,
                        routes,
                        latent,
                    },
                ) => {
                    let b = block as usize;
                    let first = self.plan.cut(b, s.experts);
                    if e.graph.shared.plan.blocks[b].0.ffn != Ffn::Moe
                        || first == s.experts
                        || latent.len() != s.latent * routes.len()
                        || routes
                            .iter()
                            .flatten()
                            .any(|&(id, _)| id as usize >= s.experts)
                    {
                        return Err("invalid remote expert".into());
                    }
                    let (ids, weights): (Vec<_>, Vec<_>) = routes
                        .into_iter()
                        .flatten()
                        .map(|(id, p)| (id as usize, p))
                        .unzip();
                    if ids.iter().all(|&id| id < first) {
                        return Err("empty remote assignment".into());
                    }
                    let latent = latent.chunks_exact(s.latent).map(<[f32]>::to_vec).collect();
                    let rows = compute(e, |e, cache| {
                        let rows = routed(
                            cache,
                            b,
                            &ids,
                            &latent,
                            e.graph.shared.plan.dense != weights::DenseQuantMode::Bf16,
                            &mut e.graph.stats,
                            first..s.experts,
                        );
                        Ok(if first == 0 {
                            weighted_routed_sum(rows, &weights)
                        } else {
                            rows
                        })
                    })?;
                    rpc(link.send(NemoLatentExpertResp(rows.into_iter().flatten().collect())))?;
                }
                (Some(_), Draft { base, seed, depth }) if base as usize == e.tokens.len() => {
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
                    Some(split),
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
            &mut e.graph.gdp_buffers,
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
            Output::Last => (
                e.head(std::slice::from_ref(h.last().unwrap()), false)?,
                vec![],
            ),
            Output::All => (e.head(h, false)?, vec![]),
            Output::Greedy => (
                vec![],
                e.head(h, false)?.iter().map(|row| winner(row)).collect(),
            ),
        })
    })
}
pub struct Fleet<'a> {
    engine: &'a mut Engine,
    stage: Option<(Link, usize)>,
    pending: Option<Pending>,
    valid: bool,
}
impl Drop for Fleet<'_> {
    fn drop(&mut self) {
        self.engine.graph.remote = None;
        self.engine.reset();
    }
}
impl Fleet<'_> {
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
        let e = &mut *self.engine;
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
        let e = &mut *self.engine;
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
        settle(self.engine, self.pending.take().unwrap(), keep)?;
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
