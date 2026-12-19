//! Two-node Nano execution. Both peers open the same checkpoint.
//! Run Node::serve on B and Node::connect on A with matching fresh Link keys.
//! Only one verification window (up to eight positions) may be outstanding.
//! A lost connection discards the session. Reconnect and replay the committed prefix.
use super::*;
use crate::{
    descriptor::{Block, Ffn},
    graph::{fleet_routed as routed, weighted_routed_sum, Routes, Streams},
    weights::Files,
    KV_BYTES, RESERVE,
};
use oxe_mesh::nemo::{Frame::*, Link, Output, EXPERT_ROWS, EXPERT_VALUES};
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
    fn ids(&self, b: usize, n: usize, expert_worker: bool) -> std::ops::Range<usize> {
        let cut = self.cut(b, n);
        if expert_worker {
            cut..n
        } else {
            0..cut
        }
    }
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
    /// Let the worker admit up to sixteen complete trunk banks.
    AutoWhole,
    #[default]
    FromEnv,
}
use self::Mode::*;

fn whole_plan(blocks: impl Iterator<Item = Block>, banks: usize) -> FleetPlan {
    let mut plan = FleetPlan([Local; 41]);
    for (b, _) in blocks
        .enumerate()
        .filter(|(_, b)| b.ffn == Ffn::Moe)
        .take(banks)
    {
        plan.0[b] = RemoteWholeLayer;
    }
    plan
}

fn env_mode(desc: &crate::descriptor::Descriptor) -> Result<Mode> {
    let value = match std::env::var("OXE_NEMO_FLEET_OWNERSHIP") {
        Ok(v) => v,
        Err(std::env::VarError::NotPresent) => return Ok(Planned(Arc::new(FleetPlan::default()))),
        Err(e) => return Err(e.to_string()),
    };
    parse_mode(desc, &value)
}

pub(super) fn parse_mode(desc: &crate::descriptor::Descriptor, value: &str) -> Result<Mode> {
    if value == "whole:auto" {
        return Ok(AutoWhole);
    }
    let invalid = "expected split:K, whole:N or whole:auto for OXE_NEMO_FLEET_OWNERSHIP";
    let (mode, n) = value.split_once(':').ok_or(invalid)?;
    let n = n.parse::<usize>().map_err(|_| invalid)?;
    match mode {
        "split" => Ok(LatentExpertParallel { first_remote: n }),
        "whole" if (1..=16).contains(&n) => {
            Ok(Planned(Arc::new(whole_plan(desc.trunk.into_iter(), n))))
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
    streaming: bool,
    plan: Arc<FleetPlan>,
    experts: usize,
}
impl Remote {
    pub(crate) fn has_remote(&self, b: usize) -> bool {
        self.plan.0[b] != Local
    }

    // Frame boundaries never change expert grouping or the reduction order.
    pub(crate) fn wide(
        &mut self,
        b: usize,
        batch: &Routes,
        local: impl FnOnce(std::ops::Range<usize>) -> Result<Batch>,
    ) -> Result<Batch> {
        let Routes {
            ids,
            weights,
            latent,
        } = batch;
        let first = self.plan.cut(b, self.experts);
        let count = ids.iter().filter(|&&id| id >= first).count();
        let n = latent.len();
        let width = latent.first().ok_or("empty wide expert batch")?.len();
        if !(9..=4096).contains(&n)
            || !(1..=768).contains(&width)
            || ids.len() != n * 10
            || weights.len() != ids.len()
            || latent.iter().any(|r| r.len() != width)
        {
            return Err("invalid wide expert dimensions".into());
        }
        if count == 0 {
            return Ok(weighted_routed_sum(local(0..first)?, weights));
        }
        rpc(self.link.send(WideExperts {
            block: b as u32,
            rows: n as u32,
        }))?;
        for (index, chunk) in latent.chunks(EXPERT_ROWS).enumerate() {
            let routes = (0..chunk.len())
                .map(|i| {
                    std::array::from_fn(|j| {
                        let k = (index * EXPERT_ROWS + i) * 10 + j;
                        (ids[k] as u32, weights[k])
                    })
                })
                .collect();
            rpc(self.link.send(NemoLatentExpertReq {
                block: b as u32,
                routes,
                latent: chunk.iter().flatten().copied().collect(),
            }))?;
        }
        let mut rows = if first == 0 {
            vec![vec![]; n]
        } else {
            local(0..first)?
        };
        let mut missing = rows.iter_mut().filter(|v| v.is_empty());
        let mut remaining = if first == 0 { n } else { count };
        while remaining > 0 {
            let take = remaining.min(EXPERT_VALUES / width);
            let NemoLatentExpertResp(y) = rpc(self.link.recv())? else {
                return Err("missing wide expert reply".into());
            };
            if y.len() != take * width {
                return Err("invalid wide expert reply".into());
            }
            for src in y.chunks_exact(width) {
                *missing.next().ok_or("unexpected remote rank")? = src.to_vec();
            }
            remaining -= take;
        }
        if missing.next().is_some() {
            return Err("missing remote rank".into());
        }
        Ok(if first == 0 {
            rows
        } else {
            weighted_routed_sum(rows, weights)
        })
    }

    pub(crate) fn streams(&self, b: usize) -> bool {
        self.streaming && self.plan.0[b] == Local
    }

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

pub(super) fn fleet_reserve(batch: usize) -> Result<u64> {
    let scratch = if batch <= 8 {
        0
    } else {
        // Account for frame encoding, decoding and one bounded I/O buffer.
        weights::prefill_scratch(batch, true)
            .checked_add(8 << 20)
            .ok_or("fleet scratch overflow")?
    };
    RESERVE
        .checked_add(scratch)
        .ok_or_else(|| "fleet reserve overflow".into())
}

pub struct Node {
    pub(super) engine: Engine,
    split: Option<usize>,
    plan: Arc<FleetPlan>,
    worker: bool,
    auto: bool,
    streaming: bool,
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
        let available = available.min(live_budget()?);
        let stride = (s.latent as u64)
            .checked_mul(s.hidden as u64)
            .and_then(|n| (n / 32).checked_mul(34))
            .filter(|&n| n > 0)
            .ok_or("invalid fleet expert stride")?;
        let mode = if matches!(mode, FromEnv) {
            env_mode(&desc)?
        } else {
            mode
        };
        let auto = matches!(mode, AutoWhole);
        let batch = prefill_batch().min(ctx);
        let reserve = if matches!(mode, LayerSplit { .. }) {
            RESERVE
        } else {
            fleet_reserve(batch)?
        };
        let (split, plan) = match mode {
            LayerSplit { split } if (1..40).contains(&split) => {
                (Some(split), Arc::new(FleetPlan([Local; 41])))
            }
            LayerSplit { .. } => return Err("invalid Nano partition".into()),
            Planned(plan) => (None, plan),
            FromEnv => unreachable!(),
            AutoWhole => {
                // Expert-only workers have no dense or KV allocation.
                let banks = if worker {
                    let bank = stride
                        .checked_mul(s.experts as u64)
                        .ok_or("fleet bank overflow")?;
                    let n = available.saturating_sub(reserve) / bank;
                    if n == 0 {
                        return Err("worker cannot fit one resident Nano bank".into());
                    }
                    n.min(16) as usize
                } else {
                    // Defer ownership and any expert reads until the authenticated reply.
                    0
                };
                (None, Arc::new(whole_plan(desc.trunk.into_iter(), banks)))
            }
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
        let mut slots = 0;
        let mut banks = 0;
        let mut mixed = false;
        for (b, (_, w)) in meta.blocks.iter().enumerate() {
            if !w.experts.is_empty() {
                slots += plan.ids(b, s.experts, worker && split.is_none()).len();
                mixed |= matches!(plan.0[b], SplitAt(_));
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
        let fixed = meta
            .bytes
            .checked_add(kv)
            .and_then(|n| n.checked_add(reserve))
            .ok_or("fleet memory overflow")?;
        let hybrid = !worker && !mixed && (auto || banks > 0);
        // Eight positions can need ten distinct local routes each.
        let minimum = if hybrid { slots.min(80) } else { slots };
        let required = (minimum as u64)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(fixed))
            .ok_or("fleet expert memory overflow")?;
        if available < required {
            return Err(format!(
                "Nano partition requires {required} bytes, available {available}"
            ));
        }
        let capacity = ((available - fixed) / stride).min(slots as u64) as usize;
        drop(meta);
        let pool = pool(&[])?;
        let loaded = pool
            .decode
            .install(|| files.partition(&desc, s, true, compact, Some(layers)))?;
        let engine = Engine::new(
            (loaded, capacity),
            s,
            ctx,
            INITIAL_DEPTH,
            pool,
            false,
            system_available,
        )?;
        if engine.graph.shared.batch.min(ctx) != batch {
            return Err("Nano prefill batch changed during admission".into());
        }
        let node = Self {
            engine,
            split,
            plan,
            worker,
            auto,
            streaming: capacity < slots,
        };
        if !node.streaming && (!auto || worker) {
            node.populate()?;
        }
        Ok(node)
    }
    fn populate(&self) -> Result<()> {
        let s = self.engine.graph.s;
        let mut arena = self.engine.graph.shared.lock()?;
        if arena.cache.unused_bytes() == 0 {
            return Ok(());
        }
        for (b, (_, w)) in self.engine.graph.shared.plan.blocks.iter().enumerate() {
            if w.experts.is_empty() {
                continue;
            }
            let jobs: Vec<_> = self
                .plan
                .ids(b, s.experts, self.worker && self.split.is_none())
                .filter(|&id| !arena.cache.resident(b, id))
                .map(|id| (b * s.experts + id, 0, w.experts[id].clone()))
                .collect();
            arena.cache.preload(&jobs)?;
        }
        Ok(())
    }
    fn auto_banks(&self) -> usize {
        self.plan
            .0
            .iter()
            .filter(|&&o| o == RemoteWholeLayer)
            .count()
    }
    fn accept_banks(&mut self, banks: usize) -> Result<()> {
        let previous = self.auto_banks();
        if previous != 0 {
            if previous != banks {
                return Err("worker ownership changed, reopen coordinator".into());
            }
            // A previous connect may have failed partway through preload.
            return if self.streaming {
                Ok(())
            } else {
                self.populate()
            };
        }
        let blocks = &self.engine.graph.shared.plan.blocks;
        let plan = whole_plan(blocks[..40].iter().map(|(b, _)| *b), banks);
        let slots = blocks
            .iter()
            .enumerate()
            .filter(|(i, _)| plan.0[*i] == Local)
            .map(|(_, (_, w))| w.experts.len())
            .sum();
        let mut arena = self.engine.graph.shared.lock()?;
        arena.cache.shrink(slots)?;
        self.streaming = arena.cache.capacity() < slots;
        drop(arena);
        self.plan = Arc::new(plan);
        if !self.streaming {
            self.populate()?;
        }
        Ok(())
    }
    fn handshake(&self, link: &mut Link) -> Result<()> {
        let mut layout = vec![self.engine.ctx as u32];
        if self.split.is_none() {
            layout.push(self.engine.graph.shared.batch.min(self.engine.ctx) as u32);
        }
        if self.auto {
            layout.push(u32::MAX);
            layout.extend(
                self.engine
                    .graph
                    .shared
                    .plan
                    .blocks
                    .iter()
                    .enumerate()
                    .filter_map(|(i, (b, _))| (b.ffn == Ffn::Moe).then_some(i as u32)),
            );
        } else if let Some(split) = self.split {
            // Stage protocol v3. Reject old peers before exchanging any rows.
            layout.extend([split as u32, oxe_mesh::nemo::STAGE_PROTOCOL])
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
        if self.auto {
            let WholeBanks(n) = rpc(link.recv())? else {
                return Err("expected worker bank count".into());
            };
            self.accept_banks(n as usize)?;
        }
        let stage = if let Some(split) = self.split {
            Some((link, split))
        } else {
            self.engine.graph.remote = Some(Remote {
                link,
                streaming: self.streaming,
                plan: self.plan.clone(),
                experts: self.engine.graph.s.experts,
            });
            None
        };
        Ok(Fleet {
            engine: &mut self.engine,
            stage,
            pending: None,
            next: vec![],
            stagger: std::env::var("OXE_NEMO_FLEET_STAGGER").as_deref() == Ok("1"),
            valid: true,
        })
    }
    pub fn serve(&mut self, mut link: Link) -> Result<()> {
        if !self.worker {
            return Err("expected worker partition".into());
        }
        self.handshake(&mut link)?;
        if self.auto {
            rpc(link.send(WholeBanks(self.auto_banks() as u32)))?;
        }
        let result = self.session(link);
        self.engine.reset();
        self.engine.graph.embeddings.clear();
        result
    }
    fn session(&mut self, mut link: Link) -> Result<()> {
        let e = &mut self.engine;
        let s = e.graph.s;
        loop {
            match (self.split, rpc(link.recv())?) {
                (None, WideExperts { block, rows }) => {
                    let first = self.plan.cut(block as usize, s.experts);
                    serve_wide(e, &mut link, block, rows, first)?;
                }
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
                    if routes.len() > 8
                        || e.graph.shared.plan.blocks[b].0.ffn != Ffn::Moe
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
                (
                    Some(_),
                    Draft {
                        base,
                        seed,
                        depth,
                        embedding,
                    },
                ) if base as usize == e.tokens.len() && embedding.len() == s.d => {
                    e.check(&[seed])?;
                    remember(&mut e.graph, seed, embedding);
                    let t = stage_draft(e, seed, depth as usize, Some(&mut link))?;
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
                        embeddings,
                    },
                ) if base as usize == e.tokens.len()
                    && cut as usize == split
                    && embeddings.len() == tokens.len() * s.d
                    && wide.len() == tokens.len() * 3 * s.d =>
                {
                    e.check(&tokens)?;
                    for (&id, row) in tokens.iter().zip(embeddings.chunks_exact(s.d)) {
                        remember(&mut e.graph, id, row.to_vec());
                    }
                    let mut streams = wide
                        .chunks_exact(3 * s.d)
                        .map(|row| std::array::from_fn(|i| row[i * s.d..][..s.d].to_vec()))
                        .collect();
                    let window = verify(e, tokens, &mut streams, split..40)?;
                    let (rows, ids) = project(e, &window.hidden, output)?;
                    if matches!(output, Output::Greedy | Output::Step) {
                        let (keep, seed) = decision(&window.tokens, &ids);
                        settle(e, window, keep)?;
                        let proposal = if output == Output::Greedy && e.tokens.len() < e.ctx {
                            stage_draft(e, seed, 3, None)?
                        } else {
                            vec![seed]
                        };
                        rpc(link.send(Winners { ids, proposal }))?;
                        continue;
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

// Reassemble one admitted sweep. Only the worker's owned ranks are evaluated.
fn serve_wide(e: &mut Engine, link: &mut Link, block: u32, rows: u32, first: usize) -> Result<()> {
    let s = e.graph.s;
    let b = block as usize;
    let n = rows as usize;
    if n > e.ctx.min(e.graph.shared.batch)
        || first == s.experts
        || e.graph.shared.plan.blocks[b].0.ffn != Ffn::Moe
    {
        return Err("unadmitted wide expert request".into());
    }
    let mut batch = Routes::default();
    while batch.latent.len() < n {
        let NemoLatentExpertReq {
            block: part,
            routes,
            latent,
        } = rpc(link.recv())?
        else {
            return Err("missing wide expert chunk".into());
        };
        if part != block
            || routes.len() != (n - batch.latent.len()).min(EXPERT_ROWS)
            || routes.len().checked_mul(s.latent) != Some(latent.len())
        {
            return Err("invalid wide expert chunk".into());
        }
        for (id, p) in routes.into_iter().flatten() {
            if id as usize >= s.experts {
                return Err("invalid remote expert".into());
            }
            batch.ids.push(id as usize);
            batch.weights.push(p);
        }
        batch
            .latent
            .extend(latent.chunks_exact(s.latent).map(<[f32]>::to_vec));
    }
    if batch.ids.iter().all(|&id| id < first) {
        return Err("empty remote assignment".into());
    }
    let shared = e.shared();
    let mut arena = shared.lock()?;
    let pool = shared.prefill_pool.as_ref().unwrap_or(&shared.pool);
    let cache = &mut arena.cache;
    let mut outputs = pool.install(|| {
        crate::graph::stream_outputs(
            &shared.plan.blocks[b].1,
            b,
            cache,
            &batch,
            shared.plan.dense != weights::DenseQuantMode::Bf16,
            &mut e.graph.stats,
            None,
            first..s.experts,
        )
    })?;
    drop(arena);
    if first == 0 {
        outputs = weighted_routed_sum(outputs, &batch.weights);
    } else {
        outputs.retain(|row| !row.is_empty());
    }
    for chunk in outputs.chunks(EXPERT_VALUES / s.latent) {
        rpc(link.send(NemoLatentExpertResp(
            chunk.iter().flatten().copied().collect(),
        )))?;
    }
    Ok(())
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

fn remember(graph: &mut Graph, id: u32, row: Row) {
    let recent = &mut graph.embeddings;
    recent.retain(|(t, _)| *t != id);
    if recent.len() == 8 {
        recent.remove(0);
    }
    recent.push((id, row));
}

// Explicit drafts can ask A for missing rows. During self-settlement the
// winner is still unknown to A, so stop at the first unavailable input.
fn stage_draft(
    e: &mut Engine,
    seed: u32,
    depth: usize,
    mut link: Option<&mut Link>,
) -> Result<Vec<u32>> {
    let room = depth.min(e.ctx - e.tokens.len() - 1);
    compute(e, |e, cache| {
        let draft = e.propose_with_tail(
            cache,
            seed,
            (&[], false),
            room,
            |graph, id| {
                if graph.embeddings.iter().any(|(t, _)| *t == id) {
                    return Ok(true);
                }
                let Some(link) = link.as_mut() else {
                    return Ok(false);
                };
                rpc(link.send(NeedRow(id)))?;
                let Embedding(row) = rpc(link.recv())? else {
                    return Err("expected embedding".into());
                };
                if row.len() != graph.s.d {
                    return Err("invalid embedding width".into());
                }
                remember(graph, id, row);
                Ok(true)
            },
            |_, _| (vec![], false),
        )?;
        Ok(draft.tokens)
    })
}

fn decision(tokens: &[u32], ids: &[u32]) -> (usize, u32) {
    let keep = 1 + tokens[1..]
        .iter()
        .zip(ids)
        .take_while(|(a, b)| a == b)
        .count();
    (keep, ids[keep - 1])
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
            Output::Last => (e.head(&vec![h.last().unwrap().clone()], false)?, vec![]),
            Output::All => (e.head(h, false)?, vec![]),
            Output::Greedy | Output::Step => {
                let rows = e.head(h, false)?;
                #[cfg(test)]
                if let Some(trace) = &mut e.trace {
                    trace.extend_from_slice(&rows);
                }
                (vec![], rows.iter().map(|row| winner(row)).collect())
            }
        })
    })
}
fn first_stage(e: &mut Engine, tokens: &[u32], end: usize) -> Result<(Pending, Streams, Row)> {
    let mut streams = e.graph.embed(tokens)?;
    let embeddings = if end == 40 {
        vec![]
    } else {
        streams.iter().flat_map(|r| r[0].iter().copied()).collect()
    };
    let pending = verify(e, tokens.to_vec(), &mut streams, 0..end)?;
    Ok((pending, streams, embeddings))
}

// Only speculate one local row ahead. The current seed is already
// verified, so A can advance its bank before reading the corresponding
// reply. Any transport or compute failure invalidates the entire session.
fn stage_greedy(
    e: &mut Engine,
    link: &mut Link,
    split: usize,
    tokens: &[u32],
    stagger: bool,
) -> Result<(usize, u32, Vec<u32>)> {
    let width = if stagger { 1 } else { tokens.len() };
    let mut prepared = first_stage(e, &tokens[..width], split)?;
    for (i, chunk) in tokens.chunks(width).enumerate() {
        let (pending, streams, embeddings) = prepared;
        let candidate = tokens.get(i + width);
        let output = if candidate.is_some() {
            Output::Step
        } else {
            Output::Greedy
        };
        rpc(link.send(NemoStageBoundary {
            output,
            base: e.tokens.len() as u32,
            split: split as u32,
            tokens: chunk.to_vec(),
            embeddings,
            wide: streams.into_iter().flatten().flatten().collect(),
        }))?;
        let mut current = Some(pending);
        let lookahead = if let Some(&id) = candidate {
            settle(e, current.take().unwrap(), 1)?;
            Some(first_stage(e, &[id], split)?)
        } else {
            None
        };
        let Winners { ids, proposal } = rpc(link.recv())? else {
            return Err("expected settled winners".into());
        };
        crate::graph::check_cancel(e.graph.cancel.as_deref())?;
        if ids.len() != chunk.len()
            || ids
                .iter()
                .chain(&proposal)
                .any(|&t| t as usize >= e.graph.s.vocab)
        {
            return Err("invalid target winners".into());
        }
        let (keep, seed) = decision(chunk, &ids);
        if let Some(p) = current {
            settle(e, p, keep)?;
        }
        if proposal.first() != Some(&seed) || proposal.len() > (e.ctx - e.tokens.len()).max(1) {
            return Err("invalid next proposal".into());
        }
        if let Some(next) = lookahead {
            if candidate == Some(&seed) {
                prepared = next;
                continue;
            }
            settle(e, next.0, 0)?;
        }
        return Ok((i + keep, seed, proposal));
    }
    unreachable!()
}

pub struct Fleet<'a> {
    engine: &'a mut Engine,
    stage: Option<(Link, usize)>,
    pending: Option<Pending>,
    next: Vec<u32>,
    stagger: bool,
    valid: bool,
}
impl Drop for Fleet<'_> {
    fn drop(&mut self) {
        self.engine.set_cancel(None);
        self.engine.graph.remote = None;
        self.engine.reset();
    }
}
impl Fleet<'_> {
    /// Local keys and LFU counts in the Nano server's hotset.bin format.
    pub fn profile(&self) -> Vec<u8> {
        self.engine.profile()
    }
    /// Filter remote banks before applying the local capacity limit.
    pub fn preload(&mut self, profile: &[u8]) -> Result<usize> {
        self.ready()?;
        let Some(peer) = &self.engine.graph.remote else {
            return Ok(0);
        };
        if !peer.streaming {
            return Ok(0);
        }
        let plan = peer.plan.clone();
        self.engine.preload_owned(profile, |b| plan.0[b] == Local)
    }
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
        if self.next.first() == Some(&seed) {
            self.engine.check(&[seed])?;
            return Ok(self.next.clone());
        }
        self.propose_full(seed)
    }
    /// Request a fresh draft even if the previous greedy reply contained
    /// a shorter one. Later MTP inputs may need additional row exchanges.
    pub fn propose_full(&mut self, seed: u32) -> Result<Vec<u32>> {
        self.ready()?;
        let e = &mut *self.engine;
        e.check(&[seed])?;
        self.next.clear();
        self.valid = false;
        let room = (e.ctx - e.tokens.len() - 1).min(3);
        let t = if let Some((link, _)) = &mut self.stage {
            rpc(link.send(Draft {
                base: e.tokens.len() as u32,
                seed,
                depth: room as u32,
                embedding: e.graph.shared.plan.root.m["token_embd"].embed(seed)?,
            }))?;
            let mut requests = 0;
            let t = loop {
                match rpc(link.recv())? {
                    NeedRow(id) if requests + 1 < room => {
                        requests += 1;
                        let row = e.graph.shared.plan.root.m["token_embd"].embed(id)?;
                        rpc(link.send(Embedding(row)))?;
                    }
                    Proposal(t) => break t,
                    _ => return Err("expected proposal".into()),
                }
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
        self.ready()?;
        if let Some((link, split)) = &mut self.stage {
            self.engine.check(tokens)?;
            if tokens.len() > 8 {
                return Err("verification exceeds eight positions".into());
            }
            self.valid = false;
            let base = self.engine.tokens.len();
            let (keep, seed, next) = stage_greedy(self.engine, link, *split, tokens, self.stagger)
                .inspect_err(|_| {
                    // The failed session is unusable. Expose only the last
                    // acknowledged prefix to callers collecting replay tokens.
                    self.engine.tokens.truncate(base);
                })?;
            self.next = next;
            self.valid = true;
            return Ok((keep, seed));
        }
        let (_, ids) = self.run(tokens, Output::Greedy)?;
        let result = decision(tokens, &ids);
        self.commit(result.0)?;
        Ok(result)
    }
    /// A cancelled stage session must be dropped and replayed on fresh links.
    pub fn set_cancel(&mut self, flag: Option<Arc<std::sync::atomic::AtomicBool>>) {
        self.engine.set_cancel(flag);
    }
    fn run(&mut self, tokens: &[u32], output: Output) -> Result<(Batch, Vec<u32>)> {
        self.ready()?;
        if tokens.len() > 8 {
            return Err("verification exceeds eight positions".into());
        }
        let e = &mut *self.engine;
        e.check(tokens)?;
        self.valid = false;
        self.next.clear();
        let end = self.stage.as_ref().map_or(40, |(_, split)| *split);
        let (p, streams, embeddings) = first_stage(e, tokens, end)?;
        let rows = if let Some((link, split)) = &mut self.stage {
            rpc(link.send(NemoStageBoundary {
                output,
                base: e.tokens.len() as u32,
                split: *split as u32,
                tokens: tokens.to_vec(),
                embeddings,
                wide: streams.into_iter().flatten().flatten().collect(),
            }))?;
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
        if self.stage.is_none() && tokens.len() > 8 && self.engine.graph.shared.batch > 8 {
            self.ready()?;
            self.valid = false;
            // Committed prompt rows use the normal tiled forward, with no
            // speculative journal. A failed transfer requires reconnect.
            let result = self.engine.prefill(tokens);
            self.engine.graph.stats.prefilling = false;
            self.valid = result.is_ok();
            return result;
        }
        // Stage boundaries and speculative decisions stay limited to eight.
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

#[cfg(test)]
mod stage_tests {
    use super::*;
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
    use weights::DenseQuantMode::Bf16;

    // Link flushes once per authenticated frame. Optionally cancel as soon
    // as the first boundary is on the wire, before speculative work starts.
    struct Counted {
        io: UnixStream,
        frames: Arc<AtomicUsize>,
        cancel: Option<Arc<AtomicBool>>,
    }
    impl Read for Counted {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.io.read(buf)
        }
    }
    impl Write for Counted {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.io.write(buf)
        }
        fn flush(&mut self) -> io::Result<()> {
            if self.frames.fetch_add(1, Relaxed) == 0 {
                if let Some(flag) = &self.cancel {
                    flag.store(true, Relaxed);
                }
            }
            self.io.flush()
        }
    }
    fn bits(row: &Row) -> Vec<u32> {
        row.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn settled_and_staggered_logits_and_exchanges() {
        for (split, stagger) in [(20, false), (21, true)] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("stage.gguf");
            let mut plain = mini::stage_fixture(&path);
            let s = plain.graph.s;
            let node = |worker| {
                Node::load(&path, 32, 32 << 30, LayerSplit { split }, worker, s, Bf16).unwrap()
            };
            let mut a = node(false);
            let mut b = node(true);
            let (files, desc) = Files::open(&path).unwrap();
            let full = files.partition(&desc, s, false, Bf16, Some(0..41)).unwrap();
            let left = &a.engine.graph.shared.plan;
            let right = &b.engine.graph.shared.plan;
            assert!(left.root.m.contains_key("token_embd"));
            assert!(!right.root.m.contains_key("token_embd"));
            assert_eq!(left.bytes + right.bytes, full.bytes);
            assert_eq!(NANO.d * NANO.vocab * 2, 3 << 29);
            assert!(!a.streaming && !b.streaming);
            b.engine.trace = Some(vec![]);
            let (client, server) = UnixStream::pair().unwrap();
            let worker = std::thread::spawn(move || {
                b.serve(Link::new(server, [9; 32], true)).unwrap();
                b.engine.trace.take().unwrap()
            });
            let frames = Arc::new(AtomicUsize::new(0));
            let client = Counted {
                io: client,
                frames: frames.clone(),
                cancel: None,
            };
            let mut fleet = a.connect(Link::new(client, [9; 32], false)).unwrap();
            fleet.stagger = stagger;
            let mut seed = winner(&plain.prefill(&[2, 3]).unwrap());
            assert_eq!(seed, winner(&fleet.prefill(&[2, 3]).unwrap()));
            let mut expected = vec![];
            let mut drafted = false;
            // Full, partial, consecutive first-draft misses and recovery.
            for keep in [4, 2, 1, 1, 4] {
                let snap = plain.snapshot();
                let mut inputs = vec![seed];
                let mut next = seed;
                for i in 1..=4 {
                    let row = plain.decode(inputs[i - 1]).unwrap();
                    let id = winner(&row);
                    if i == keep {
                        next = id;
                    }
                    if !stagger || i <= keep {
                        expected.push(bits(&row));
                    }
                    if i < 4 {
                        inputs.push(if i == keep {
                            (id + 1) % s.vocab as u32
                        } else {
                            id
                        });
                    }
                }
                plain.restore(&snap).unwrap();
                for &id in &inputs[..keep] {
                    plain.decode(id).unwrap();
                }
                frames.store(0, Relaxed);
                assert_eq!(fleet.greedy(&inputs).unwrap(), (keep, next));
                assert_eq!(fleet.tokens(), plain.tokens());
                let proposal = fleet.propose(next).unwrap();
                let draft = compute(&mut plain, |e, c| e.propose(c, next, &[], 3)).unwrap();
                assert!(draft.starts_with(&proposal));
                drafted |= proposal.len() > 1;
                assert_eq!(frames.load(Relaxed), if stagger { keep } else { 1 });
                seed = next;
            }
            assert!(drafted);
            assert_eq!(
                fleet.propose_full(seed).unwrap(),
                compute(&mut plain, |e, c| e.propose(c, seed, &[], 3)).unwrap()
            );
            let row = fleet.verify(&[seed]).unwrap().pop().unwrap();
            fleet.commit(0).unwrap();
            assert_eq!(bits(&row), bits(&plain.decode(seed).unwrap()));
            assert_eq!(bits(&row), bits(&fleet.prefill(&[seed]).unwrap()));
            fleet.close().unwrap();
            let actual = worker.join().unwrap();
            assert_eq!(actual.iter().map(bits).collect::<Vec<_>>(), expected);
        }
    }

    #[test]
    fn cancel_stagger_then_reconnect() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cancel.gguf");
        let mut plain = mini::stage_fixture(&path);
        let node = |worker| {
            Node::load(
                &path,
                32,
                32 << 30,
                LayerSplit { split: 20 },
                worker,
                plain.graph.s,
                Bf16,
            )
            .unwrap()
        };
        let mut a = node(false);
        let mut b = node(true);
        let (client, server) = UnixStream::pair().unwrap();
        let (fresh, peer) = UnixStream::pair().unwrap();
        let worker = std::thread::spawn(move || {
            assert!(b.serve(Link::new(server, [1; 32], true)).is_err());
            assert!(b.engine.tokens().is_empty());
            b.serve(Link::new(peer, [2; 32], true)).unwrap();
        });
        let frames = Arc::new(AtomicUsize::new(1));
        let flag = Arc::new(AtomicBool::new(false));
        let client = Counted {
            io: client,
            frames: frames.clone(),
            cancel: Some(flag.clone()),
        };
        let mut fleet = a.connect(Link::new(client, [1; 32], false)).unwrap();
        fleet.stagger = true;
        fleet.prefill(&[2, 3]).unwrap();
        fleet.set_cancel(Some(flag));
        frames.store(0, Relaxed);
        assert!(fleet.greedy(&[1, 2]).unwrap_err().contains("cancelled"));
        assert_eq!(fleet.tokens(), &[2, 3]);
        assert!(fleet.verify(&[1]).is_err());
        drop(fleet);
        let mut fleet = a.connect(Link::new(fresh, [2; 32], false)).unwrap();
        assert!(fleet.tokens().is_empty());
        assert_eq!(
            bits(&fleet.prefill(&[2, 3, 1]).unwrap()),
            bits(&plain.prefill(&[2, 3, 1]).unwrap())
        );
        fleet.close().unwrap();
        worker.join().unwrap();
    }
}
