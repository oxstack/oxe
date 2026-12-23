//! Two-node Nano execution. Both peers open the same checkpoint.
//! Run Node::serve on B and Node::connect on A with matching fresh Link keys.
//! One remote window (up to eight positions) and one private local seed may be outstanding.
//! A lost connection discards the session. Reconnect and replay the committed prefix.
use super::*;
#[path = "wavefront.rs"]
pub mod wavefront;
use crate::{
    descriptor::{Block, Ffn, Mixer},
    graph::{fleet_routed as routed, weighted_routed_sum, Routes, Streams},
    mxfp4::Input,
    weights::Files,
    RESERVE,
};
use oxe_mesh::nemo::{Frame, Frame::*, Link, Output, EXPERT_ROWS, EXPERT_VALUES};
use std::io;
#[cfg(test)]
use std::time::Instant;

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
    let mut eligible: Vec<_> = blocks
        .enumerate()
        .filter(|(_, b)| b.ffn == Ffn::Moe)
        .collect();
    // Stable within each mixer class. DSA gives the longest overlap.
    eligible.sort_by_key(|(_, block)| block.mixer != Mixer::Dsa);
    for (b, _) in eligible.into_iter().take(banks) {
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
pub(super) fn live_budget() -> Result<u64> {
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
fn expert_request(
    block: u32,
    routes: Vec<[(u32, f32); 10]>,
    rows: &[Row],
    inputs: &[Input<'_>],
) -> Frame {
    if let Some(latent) = inputs
        .iter()
        .map(Input::to_wire)
        .collect::<Option<Vec<_>>>()
    {
        CompactExpertReq {
            block,
            routes,
            latent,
        }
    } else {
        NemoLatentExpertReq {
            block,
            routes,
            latent: rows.iter().flatten().copied().collect(),
        }
    }
}

#[derive(Default)]
struct Received {
    batch: Routes,
    packed: Vec<Input<'static>>,
}

impl Received {
    fn append(&mut self, frame: Frame, b: usize, n: usize, s: Shape, compact: bool) -> Result<()> {
        let routes = match frame {
            CompactExpertReq {
                block,
                routes,
                latent,
            } if compact
                && s.latent == 768
                && block as usize == b
                && routes.len() == n
                && latent.len() == n
                && self.batch.latent.is_empty() =>
            {
                self.packed.extend(latent.iter().map(Input::from_wire));
                routes
            }
            NemoLatentExpertReq {
                block,
                routes,
                latent,
            } if block as usize == b
                && routes.len() == n
                && latent.len() == n * s.latent
                && self.packed.is_empty() =>
            {
                self.batch
                    .latent
                    .extend(latent.chunks_exact(s.latent).map(<[f32]>::to_vec));
                routes
            }
            _ => return Err("invalid remote expert chunk".into()),
        };
        for (id, p) in routes.into_iter().flatten() {
            if id as usize >= s.experts {
                return Err("invalid remote expert".into());
            }
            self.batch.ids.push(id as usize);
            self.batch.weights.push(p);
        }
        Ok(())
    }

    fn inputs(&self, compact: bool) -> std::borrow::Cow<'_, [Input<'_>]> {
        if self.packed.is_empty() {
            std::borrow::Cow::Owned(Input::batch(&self.batch.latent, compact))
        } else {
            std::borrow::Cow::Borrowed(&self.packed)
        }
    }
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
        inputs: &[Input<'_>],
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
            || inputs.len() != n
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
        for (index, (chunk, prepared)) in latent
            .chunks(EXPERT_ROWS)
            .zip(inputs.chunks(EXPERT_ROWS))
            .enumerate()
        {
            let routes = (0..chunk.len())
                .map(|i| {
                    std::array::from_fn(|j| {
                        let k = (index * EXPERT_ROWS + i) * 10 + j;
                        (ids[k] as u32, weights[k])
                    })
                })
                .collect();
            rpc(self
                .link
                .send(expert_request(b as u32, routes, chunk, prepared)))?;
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
        inputs: &[Input<'_>],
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
        rpc(self
            .link
            .send(expert_request(b as u32, routes, latent, inputs)))?;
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

pub(super) fn fleet_reserve(batch: usize, hmx: bool, stage_width: usize) -> Result<u64> {
    let scratch = if batch <= 8 {
        0
    } else {
        // Account for frame encoding, decoding and one bounded I/O buffer.
        // Wide LayerSplit keeps one FP32 embedding per token for B's MTP pass.
        let embeddings = (batch as u64)
            .checked_mul(stage_width as u64)
            .and_then(|n| n.checked_mul(4))
            .ok_or("stage embedding overflow")?;
        weights::prefill_scratch(batch, true, crate::graph::mixer_tile(hmx))
            .checked_add(embeddings)
            .and_then(|n| n.checked_add(8 << 20))
            .ok_or("fleet scratch overflow")?
    };
    RESERVE
        .checked_add(scratch)
        .ok_or_else(|| "fleet reserve overflow".into())
}

// Layer-split request protocol v1. Hello's bounded word vector carries
// the BLAKE3 digest of the validated index (magic, checkpoint, rates and
// every record hash). An empty vector means no usable pack.
const REQUEST: u64 = u64::from_le_bytes(*b"STQREQ01");

struct Sidecar {
    checkpoint: std::path::PathBuf,
    digest: Option<[u8; 32]>,
}
impl Sidecar {
    fn path(&self) -> Option<std::path::PathBuf> {
        let path = std::env::var_os("OXE_NEMO_STQ_PATH")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                if self.checkpoint.is_dir() {
                    self.checkpoint.join("model.oxstq")
                } else {
                    self.checkpoint.with_extension("oxstq")
                }
            });
        (!path
            .as_os_str()
            .as_encoded_bytes()
            .iter()
            .all(u8::is_ascii_whitespace)
            && path.is_file())
        .then_some(path)
    }

    fn attach(&mut self, e: &Engine) -> Result<[u8; 32]> {
        if let Some(id) = self.digest {
            return Ok(id);
        }
        let path = self.path().ok_or("missing Nano STQ file")?;
        let shared = &e.graph.shared;
        // A stage plan omits unowned experts. Validate the complete index
        // against metadata only, keeping the actual weights partitioned.
        let (files, desc) = Files::open(&self.checkpoint)?;
        let full = files.partition(&desc, e.graph.s, false, shared.plan.dense, 0..41, None)?;
        if full.checkpoint_fingerprint != shared.plan.checkpoint_fingerprint {
            return Err("Nano checkpoint changed".into());
        }
        let workers = shared.pool.current_num_threads();
        let tokens = MAX_VERIFY_ROWS + 1;
        let reserve = crate::stq::reserve(workers, tokens);
        let mut arena = shared.lock()?;
        arena.charge(reserve, shared.available)?;
        let result = crate::stq::Store::validated(&path, &full, workers, tokens);
        let (store, digest) = match result {
            Ok(pair) if arena.cache.capacity() > 80 => pair,
            other => {
                arena.release(reserve, shared.available);
                return Err(other
                    .err()
                    .unwrap_or_else(|| "insufficient STQ ring capacity".into()));
            }
        };
        arena.cache.decode.reserve_stq(shared.shape);
        arena.cache.attach_stq(store);
        self.digest = Some(digest);
        Ok(digest)
    }

    fn offer(&mut self, e: &Engine, fast: bool) -> Vec<u32> {
        if fast {
            if let Ok(id) = self.attach(e) {
                return id
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_le_bytes)
                    .collect();
            }
        }
        vec![]
    }
}

fn request(fast: bool, digest: Vec<u32>) -> Frame {
    Hello {
        compact: fast,
        probe: REQUEST,
        partition: digest,
    }
}

fn reset_stage(e: &mut Engine) {
    e.reset();
    e.graph.embeddings.clear();
    e.begin_request();
}

// The negotiated mode is immutable until the next acknowledged reset.
// None/Last boundaries are committed prompt chunks, including short tails.
fn stage_mode(e: &mut Engine, fast: bool, output: Output) {
    e.set_fast_stq_decode(fast && !matches!(output, Output::None | Output::Last));
}

pub struct Node {
    sidecar: Sidecar,
    pub(super) engine: Engine,
    split: Option<usize>,
    spec_ahead: bool,
    epoch: u64,
    #[cfg(test)]
    intervals: Vec<(Instant, Instant)>,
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
        Self::load_with(
            path,
            ctx,
            available,
            mode,
            worker,
            s,
            compact,
            weights::configured()?,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_with(
        path: &Path,
        ctx: usize,
        available: u64,
        mode: Mode,
        worker: bool,
        s: Shape,
        compact: weights::DenseQuantMode,
        accelerator: Option<weights::Accelerator>,
    ) -> Result<Self> {
        Self::load_partition(
            path,
            ctx,
            available,
            mode,
            worker,
            s,
            compact,
            accelerator,
            None,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn load_partition(
        path: &Path,
        ctx: usize,
        available: u64,
        mode: Mode,
        worker: bool,
        s: Shape,
        compact: weights::DenseQuantMode,
        accelerator: Option<weights::Accelerator>,
        ring: Option<std::ops::Range<usize>>,
    ) -> Result<Self> {
        if !(1..=1048576).contains(&ctx) {
            return Err("invalid context".into());
        }
        let (files, desc) = Files::open(path)?;
        let available = available
            .min(live_budget()?)
            .min(crate::slru_pool::ENGINE_BYTES);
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
        let reserve = if matches!(mode, LayerSplit { .. }) && accelerator.is_none() {
            RESERVE
        } else {
            fleet_reserve(
                batch,
                accelerator.is_some(),
                if matches!(mode, LayerSplit { .. }) {
                    s.d
                } else {
                    0
                },
            )?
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
        let partition = |load| match &ring {
            Some(range) if !worker => files.bookends(&desc, s, load, compact, range.clone()),
            Some(range) => files.partition(&desc, s, load, compact, range.clone(), None),
            None => files.partition(&desc, s, load, compact, layers.clone(), accelerator),
        };
        let meta = partition(false)?;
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
            ctx as u64 * crate::kv_budget_mode(crate::weights::kv_mode())
        };
        let spec_ahead = split.is_some()
            && !worker
            && std::env::var("OXE_NEMO_FLEET_SPEC_AHEAD").is_ok_and(|v| v.trim() == "1");
        // The third bank and one retained row (journal, streams and embedding).
        let ahead_bytes = if ring.is_some() {
            // Eight child journals plus FP32 residuals, embeddings and logits.
            prefix_bytes(s) + (32 << 20)
        } else if spec_ahead {
            prefix_bytes(s) + (4 << 20)
        } else {
            0
        };
        let fixed = meta
            .bytes
            .checked_add(kv)
            .and_then(|n| n.checked_add(ahead_bytes))
            .and_then(|n| n.checked_add(reserve))
            .ok_or("fleet memory overflow")?;
        let available = available.min(fixed.saturating_add(crate::slru_pool::SLAB_BYTES));
        let hybrid = !worker && !mixed && (auto || banks > 0);
        let mut sidecar = Sidecar {
            checkpoint: path.to_owned(),
            digest: None,
        };
        // When the MXFP4 partition cannot fit, retain the same bounded
        // streaming working set used for whole-bank hybrid execution.
        let constrained = ring.is_none()
            && split.is_some()
            && available.saturating_sub(fixed) / stride < slots as u64;
        // Eight positions can need ten distinct local routes each.
        let minimum = if hybrid || (constrained && sidecar.path().is_some()) {
            slots.min(80)
        } else {
            slots
        };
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
        let loaded = pool.decode.install(|| partition(true))?;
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
        if constrained {
            sidecar.attach(&engine)?;
        }
        let node = Self {
            sidecar,
            engine,
            spec_ahead,
            epoch: 0,
            #[cfg(test)]
            intervals: vec![],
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
            // Bind the request extension to stage v3 before exchanging rows.
            layout.extend([
                split as u32,
                oxe_mesh::nemo::STAGE_PROTOCOL,
                u32::from_le_bytes(*b"STQ1"),
            ])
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
            AllQ4HeadQ5 => layout.push(8),
            KlArbitrage => layout.push(9),
        }
        if self.auto {
            layout.push(0x44534131); // DSA-first placement v1
        }
        if self.engine.graph.shared.plan.dense != Bf16 {
            layout.push(0x51423836); // canonical Q8 expert requests
        }
        if let Some(mode) = self.engine.graph.shared.plan.accelerator {
            // Only split trunks have two attention owners. Expert-only
            // workers intentionally have no HMX runtime or DSA capability.
            #[cfg(feature = "npu-prefill")]
            if self.split.is_some()
                && self
                    .engine
                    .graph
                    .shared
                    .hmx
                    .as_ref()
                    .is_some_and(|slot| slot.dsa)
            {
                layout.push(0x44534119);
            }
            layout.push(0x484d5800 | u32::from(mode.fleet_id()));
            layout.extend(
                self.engine.graph.shared.plan.hmx_policy.as_bytes()[..16]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&w| u32::from_le_bytes(w)),
            );
            if self.split.is_some() {
                layout.push(self.engine.graph.shared.batch.min(self.engine.ctx) as u32);
            }
        }
        rpc(link.handshake(
            self.engine.graph.shared.plan.dense != weights::DenseQuantMode::Bf16,
            libm_probe(),
            layout,
        ))
    }
    /// Negotiate transport on an authenticated iroh stream before inference.
    pub fn connect_preferred(
        &mut self,
        quic: oxe_mesh::nemo::Quic,
        key: [u8; 32],
    ) -> Result<Fleet<'_>> {
        self.connect(rpc(Link::preferred(quic, key, false))?)
    }
    /// Worker counterpart to connect_preferred. Run on a blocking thread.
    pub fn serve_preferred(&mut self, quic: oxe_mesh::nemo::Quic, key: [u8; 32]) -> Result<()> {
        self.serve(rpc(Link::preferred(quic, key, true))?)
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
        self.epoch = self.epoch.checked_add(1).ok_or("session epoch exhausted")?;
        Ok(Fleet {
            sidecar: &mut self.sidecar,
            ahead: self.spec_ahead.then(|| Ahead::new(self.epoch)),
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
        self.engine.set_fast_stq_decode(false);
        self.engine.release_fast_stq_ring()?;
        result
    }
    fn session(&mut self, mut link: Link) -> Result<()> {
        let e = &mut self.engine;
        let s = e.graph.s;
        let mut active = false;
        loop {
            match (self.split, rpc(link.recv())?) {
                (
                    Some(_),
                    Hello {
                        compact: fast,
                        probe: REQUEST,
                        partition: peer,
                    },
                ) if peer.is_empty() || (fast && peer.len() == 8) => {
                    reset_stage(e);
                    let local = self.sidecar.offer(e, fast);
                    active = fast && !local.is_empty() && local == peer;
                    if !active {
                        e.release_fast_stq_ring()?;
                    }
                    e.set_fast_stq_decode(active);
                    rpc(link.send(request(active, local)))?;
                }
                (None, WideExperts { block, rows }) => {
                    let first = self.plan.cut(block as usize, s.experts);
                    serve_wide(e, &mut link, block, rows, first)?;
                }
                (Some(split), StagePrefill(rows)) if e.graph.shared.plan.accelerator.is_some() => {
                    let n = rows as usize;
                    if n > e.graph.shared.batch.min(e.ctx - e.tokens.len()) {
                        return Err("unadmitted stage batch".into());
                    }
                    let mut tokens = Vec::with_capacity(n);
                    let mut streams = Vec::with_capacity(n);
                    let mut inputs = Vec::with_capacity(n * s.d);
                    while tokens.len() < n {
                        let NemoStageBoundary {
                            output: Output::None,
                            base,
                            split: cut,
                            tokens: part,
                            embeddings,
                            wide,
                        } = rpc(link.recv())?
                        else {
                            return Err("missing stage chunk".into());
                        };
                        if cut as usize != split
                            || base as usize != e.tokens.len() + tokens.len()
                            || part.len() != (n - tokens.len()).min(8)
                            || embeddings.len() != part.len() * s.d
                            || wide.len() != part.len() * 3 * s.d
                        {
                            return Err("invalid stage chunk".into());
                        }
                        inputs.extend(embeddings);
                        tokens.extend(part);
                        streams
                            .extend(wide.chunks_exact(3 * s.d).map(|row| {
                                std::array::from_fn(|i| row[i * s.d..][..s.d].to_vec())
                            }));
                    }
                    e.check(&tokens)?;
                    prefill_layers(e, &tokens, &mut streams, split..40, &inputs)?;
                    for (&id, row) in tokens
                        .iter()
                        .zip(inputs.chunks_exact(s.d))
                        .rev()
                        .take(8)
                        .rev()
                    {
                        remember(&mut e.graph, id, row.to_vec());
                    }
                    let logits = compute(e, |e, _| {
                        let last = std::mem::take(&mut e.last);
                        let result = e.head(std::slice::from_ref(&last), false);
                        e.last = last;
                        result
                    })?;
                    rpc(link.send(Logits(logits.into_iter().next().unwrap())))?;
                }
                (_, Close) => return rpc(link.send(Ack)),
                (None, frame @ (NemoLatentExpertReq { .. } | CompactExpertReq { .. })) => {
                    let (b, n) = match &frame {
                        NemoLatentExpertReq { block, routes, .. }
                        | CompactExpertReq { block, routes, .. } => (*block as usize, routes.len()),
                        _ => unreachable!(),
                    };
                    let first = self.plan.cut(b, s.experts);
                    if n > 8
                        || e.graph.shared.plan.blocks[b].0.ffn != Ffn::Moe
                        || first == s.experts
                    {
                        return Err("invalid remote expert".into());
                    }
                    let compact = e.graph.shared.plan.dense != weights::DenseQuantMode::Bf16;
                    let mut received = Received::default();
                    received.append(frame, b, n, s, compact)?;
                    let Routes { ids, weights, .. } = &received.batch;
                    if ids.iter().all(|&id| id < first) {
                        return Err("empty remote assignment".into());
                    }
                    let inputs = received.inputs(compact);
                    let rows = compute_rows(e, n, |e, cache| {
                        let rows =
                            routed(cache, b, ids, &inputs, &mut e.graph.stats, first..s.experts);
                        Ok(if first == 0 {
                            weighted_routed_sum(rows, weights)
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
                    #[cfg(test)]
                    let start = Instant::now();
                    stage_mode(e, active, output);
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
                        #[cfg(test)]
                        self.intervals.push((start, Instant::now()));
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
                    e.set_fast_stq_decode(active);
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
    let compact = e.graph.shared.plan.dense != weights::DenseQuantMode::Bf16;
    let mut received = Received::default();
    for start in (0..n).step_by(EXPERT_ROWS) {
        received.append(
            rpc(link.recv())?,
            b,
            (n - start).min(EXPERT_ROWS),
            s,
            compact,
        )?;
    }
    let batch = &received.batch;
    if batch.ids.iter().all(|&id| id < first) {
        return Err("empty remote assignment".into());
    }
    let shared = e.shared();
    let mut arena = shared.lock()?;
    let pool = shared.wide_pool();
    let cache = &mut arena.cache;
    let mut outputs = pool.install(|| {
        crate::graph::stream_outputs(
            &shared.plan.blocks[b].1,
            b,
            cache,
            batch,
            &received.inputs(compact),
            &mut e.graph.stats,
            None,
            #[cfg(feature = "npu-prefill")]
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
    compute_rows(e, 1, run)
}

fn compute_rows<T: Send>(
    e: &mut Engine,
    rows: usize,
    run: impl FnOnce(&mut Engine, &mut Cache) -> Result<T> + Send,
) -> Result<T> {
    let shared = e.shared();
    let mut arena = shared.lock()?;
    let cache = &mut arena.cache;
    shared.verify_pool(rows).install(|| run(e, cache))
}

// Prompt-only stage pass. Commit directly like Engine::forward_inner. A
// failed transfer invalidates the session, so there is no speculative journal.
fn prefill_layers(
    e: &mut Engine,
    tokens: &[u32],
    streams: &mut Streams,
    layers: std::ops::Range<usize>,
    inputs: &[f32],
) -> Result<()> {
    let shared = e.shared();
    #[cfg(feature = "npu-prefill")]
    let _stream = shared
        .hmx
        .as_ref()
        .filter(|rt| rt.uses_prefill_device(tokens.len()))
        .map(crate::hmx::Stream::start)
        .transpose()?;
    let mut arena = shared.lock()?;
    let pool = shared.wide_pool();
    e.graph.stats.prefilling = true;
    let cache = &mut arena.cache;
    let result = pool.install(|| {
        let mut journal = Journal::new();
        journal.resize_with(40, Vec::new);
        let last = layers.end == 40;
        e.graph
            .layers(cache, layers, streams, &mut e.bank, &mut journal, None)?;
        if last {
            let h = e.graph.readout(streams);
            let tile = e.graph.tile;
            for ((t, hidden), rows) in tokens
                .chunks(tile)
                .zip(h.chunks(tile))
                .zip(inputs.chunks(tile * e.graph.s.d))
            {
                e.commit_rows(cache, t, hidden, None, false, Some(rows))?;
            }
        } else {
            e.tokens.extend_from_slice(tokens);
        }
        Ok(())
    });
    e.graph.stats.prefilling = false;
    result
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
            (room, e.depth.min(e.graph.shared.mtp_max)),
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
            (|_, _| (vec![], false), |_, _, _| true),
        )?;
        e.truncate(e.tokens.len());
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
    compute_rows(e, tokens.len(), |e, cache| {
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
            0..keep,
            #[cfg(feature = "npu-prefill")]
            e.graph.shared.hmx.as_ref(),
            #[cfg(feature = "npu-prefill")]
            &mut e.graph.stats,
        )?;
    }
    if keep > 0 {
        std::mem::swap(&mut e.bank, &mut e.scratch);
    }
    if p.hidden.is_empty() {
        e.tokens.extend_from_slice(&p.tokens[..keep]);
    } else if keep > 0 {
        compute(e, |e, cache| {
            e.commit_rows(cache, &p.tokens[..keep], &p.hidden, None, false, None)
        })?
    }
    Ok(())
}

fn project(e: &mut Engine, h: &Batch, output: Output) -> Result<(Batch, Vec<u32>)> {
    e.shared().verify_pool(h.len()).install(|| {
        Ok(match output {
            Output::None => (vec![], vec![]),
            Output::Last => (
                e.head(std::slice::from_ref(h.last().unwrap()), false)?,
                vec![],
            ),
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

type Prepared = (Pending, Streams, Row);

struct Prediction {
    epoch: u64,
    parent: u64,
    extent: usize,
    seed: u32,
    row: Prepared,
}

// The committed bank stays untouched. Scratch holds the uncommitted parent,
// spare the child. KV is append-only up to the decision on the parent.
struct Ahead {
    epoch: u64,
    window: u64,
    spare: Vec<Gdp>,
    child: Option<Prediction>,
    #[cfg(test)]
    source: Option<Vec<u32>>,
    #[cfg(test)]
    reused: usize,
    #[cfg(test)]
    intervals: Vec<(Instant, Instant)>,
}

fn predict(history: &[u32], inputs: &[u32]) -> u32 {
    // Bound the search independently of context length. Prefer recent ties.
    let tail = &history[history.len().saturating_sub(2048)..];
    let mut ids = Vec::with_capacity(tail.len() + inputs.len());
    ids.extend_from_slice(tail);
    ids.extend_from_slice(inputs);
    for n in (1..=16.min(ids.len() - 1)).rev() {
        if let Some(i) = ids
            .windows(n + 1)
            .rposition(|w| w[..n] == ids[ids.len() - n..])
        {
            return ids[i + n];
        }
    }
    *inputs.last().unwrap()
}

impl Ahead {
    fn new(epoch: u64) -> Self {
        Self {
            epoch,
            window: 0,
            spare: vec![Gdp::default(); 40],
            child: None,
            #[cfg(test)]
            source: None,
            #[cfg(test)]
            reused: 0,
            #[cfg(test)]
            intervals: vec![],
        }
    }

    // Read the parent's output as the base, writing only into the third bank.
    fn extend(&mut self, e: &mut Engine, ids: &[u32], split: usize) -> Result<Prepared> {
        std::mem::swap(&mut e.bank, &mut e.scratch);
        std::mem::swap(&mut self.spare, &mut e.scratch);
        let result = first_stage(e, ids, split);
        std::mem::swap(&mut self.spare, &mut e.scratch);
        std::mem::swap(&mut e.bank, &mut e.scratch);
        result
    }

    fn launch(&mut self, e: &mut Engine, ids: &[u32], split: usize) -> Result<()> {
        self.window = self.window.checked_add(1).ok_or("window id exhausted")?;
        let extent = e.tokens.len() + ids.len();
        if extent < e.ctx {
            let history = &e.tokens[..];
            #[cfg(test)]
            let history = self.source.as_deref().unwrap_or(history);
            let seed = predict(history, ids);
            #[cfg(test)]
            let start = Instant::now();
            let row = self.extend(e, &[seed], split)?;
            #[cfg(test)]
            self.intervals.push((start, Instant::now()));
            self.child = Some(Prediction {
                epoch: self.epoch,
                parent: self.window,
                extent,
                seed,
                row,
            });
        }
        Ok(())
    }

    fn resolve(&mut self, e: &mut Engine, winner: Option<u32>) {
        // Sampled callers supply the actual next input only on the next verify.
        if self.child.as_ref().is_some_and(|p| {
            p.epoch != self.epoch
                || p.parent != self.window
                || p.extent != e.tokens.len()
                || winner.is_some_and(|id| id != p.seed)
        }) {
            self.child = None;
            e.truncate(e.tokens.len());
        }
    }

    fn prepare(&mut self, e: &mut Engine, ids: &[u32], split: usize) -> Result<Prepared> {
        self.resolve(e, Some(ids[0]));
        let Some(child) = self.child.take() else {
            return first_stage(e, ids, split);
        };
        #[cfg(test)]
        {
            self.reused += 1;
        }
        let (mut p, mut streams, mut embeddings) = child.row;
        std::mem::swap(&mut self.spare, &mut e.scratch);
        // MTP may have added a suffix since the seed was prepared. Preserve
        // the single exchange and a single replay journal for partial commits.
        if ids.len() > 1 {
            let (tail, more, rows) = self.extend(e, &ids[1..], split)?;
            std::mem::swap(&mut self.spare, &mut e.scratch);
            for (dst, src) in p.journal.iter_mut().zip(tail.journal) {
                dst.extend(src);
            }
            p.tokens.extend(tail.tokens);
            streams.extend(more);
            embeddings.extend(rows);
        }
        Ok((p, streams, embeddings))
    }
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
    mut ahead: Option<&mut Ahead>,
) -> Result<(usize, u32, Vec<u32>)> {
    let width = if stagger && ahead.is_none() {
        1
    } else {
        tokens.len()
    };
    let mut prepared = match ahead.as_deref_mut() {
        Some(a) => a.prepare(e, tokens, split)?,
        None => first_stage(e, &tokens[..width], split)?,
    };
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
        if let Some(a) = ahead.as_deref_mut() {
            a.launch(e, chunk, split)?;
        }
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
            if let Some(a) = ahead.as_deref_mut() {
                a.resolve(e, Some(seed));
            }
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
    sidecar: &'a mut Sidecar,
    engine: &'a mut Engine,
    stage: Option<(Link, usize)>,
    pending: Option<Pending>,
    next: Vec<u32>,
    stagger: bool,
    ahead: Option<Ahead>,
    valid: bool,
}
impl Drop for Fleet<'_> {
    fn drop(&mut self) {
        self.engine.set_cancel(None);
        self.engine.graph.remote = None;
        self.engine.reset();
        self.engine.graph.embeddings.clear();
        self.engine.set_fast_stq_decode(false);
        let _ = self.engine.release_fast_stq_ring();
    }
}
impl Fleet<'_> {
    /// Start a fresh layer-split request, discarding all prior KV and
    /// predictions. Pass true only for explicit :fast. Returns the agreed
    /// decode mode. Existing callers that omit this remain strict.
    pub fn begin_request(&mut self, fast: bool) -> Result<bool> {
        self.ready()?;
        let Some((link, _)) = &mut self.stage else {
            return Err("request negotiation requires a layer split".into());
        };
        self.valid = false;
        self.next.clear();
        if let Some(a) = &mut self.ahead {
            *a = Ahead::new(a.epoch);
        }
        reset_stage(self.engine);
        let local = self.sidecar.offer(self.engine, fast);
        rpc(link.send(request(fast, local.clone())))?;
        let Hello {
            compact: active,
            probe: REQUEST,
            partition: peer,
        } = rpc(link.recv())?
        else {
            return Err("missing Nano request acknowledgement".into());
        };
        if active != (fast && !local.is_empty() && local == peer) || !matches!(peer.len(), 0 | 8) {
            return Err("invalid Nano STQ negotiation".into());
        }
        if !active {
            self.engine.release_fast_stq_ring()?;
            if fast {
                eprintln!("Nano fleet :fast falling back to strict MXFP4 (missing, invalid or mismatched STQ sidecar)");
            }
        }
        self.engine.set_fast_stq_decode(active);
        self.valid = true;
        Ok(active)
    }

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
            let (keep, seed, next) = stage_greedy(
                self.engine,
                link,
                *split,
                tokens,
                self.stagger,
                self.ahead.as_mut(),
            )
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
        let (p, streams, embeddings) = match &mut self.ahead {
            Some(a) => a.prepare(e, tokens, end)?,
            None => first_stage(e, tokens, end)?,
        };
        let rows = if let Some((link, split)) = &mut self.stage {
            rpc(link.send(NemoStageBoundary {
                output,
                base: e.tokens.len() as u32,
                split: *split as u32,
                tokens: tokens.to_vec(),
                embeddings,
                wide: streams.into_iter().flatten().flatten().collect(),
            }))?;
            if output == Output::All {
                if let Some(a) = &mut self.ahead {
                    a.launch(e, tokens, end)?;
                }
            }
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
        if let Some(a) = &mut self.ahead {
            a.resolve(self.engine, None);
        }
        self.valid = true;
        Ok(())
    }
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Row> {
        self.ready()?;
        let active = self.engine.graph.stats.fast_stq;
        self.engine.set_fast_stq_decode(false);
        let result = self.strict_prefill(tokens);
        self.engine.set_fast_stq_decode(active);
        result
    }
    fn strict_prefill(&mut self, tokens: &[u32]) -> Result<Row> {
        self.engine.check(tokens)?;
        if let Some(a) = &mut self.ahead {
            if a.child.take().is_some() {
                self.engine.truncate(self.engine.tokens.len());
            }
        }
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
        // Coalesce bounded stage frames only for committed HMX prompts.
        let batch = self.engine.graph.shared.batch;
        if self.stage.is_some()
            && self.engine.graph.shared.plan.accelerator.is_some()
            && batch > 8
            && tokens.len() > 8
        {
            self.ready()?;
            self.valid = false;
            let (link, split) = self.stage.as_mut().unwrap();
            let e = &mut self.engine;
            let mut last = vec![];
            for chunk in tokens.chunks(batch) {
                if chunk.len() <= 8 {
                    self.valid = true;
                    return self.prefill(chunk);
                }
                let base = e.tokens.len();
                let mut streams = e.graph.embed(chunk)?;
                let inputs: Vec<_> = streams.iter().flat_map(|r| r[0].iter().copied()).collect();
                prefill_layers(e, chunk, &mut streams, 0..*split, &[])?;
                rpc(link.send(StagePrefill(chunk.len() as u32)))?;
                for (i, part) in chunk.chunks(8).enumerate() {
                    rpc(link.send(NemoStageBoundary {
                        output: Output::None,
                        base: (base + i * 8) as u32,
                        split: *split as u32,
                        tokens: part.to_vec(),
                        embeddings: inputs[i * 8 * e.graph.s.d..][..part.len() * e.graph.s.d]
                            .to_vec(),
                        wide: streams[i * 8..][..part.len()]
                            .iter()
                            .flatten()
                            .flatten()
                            .copied()
                            .collect(),
                    }))?;
                }
                let Logits(row) = rpc(link.recv())? else {
                    return Err("missing stage logits".into());
                };
                if row.len() != e.graph.s.vocab {
                    return Err("invalid stage logits".into());
                }
                last = row;
            }
            self.valid = true;
            return Ok(last);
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
mod tests {
    use super::*;
    #[test]
    fn whole_banks_prioritize_dsa() {
        let desc = crate::descriptor::Descriptor::from_params(include_bytes!("../tests/nano.json"))
            .unwrap();
        let order = [3, 7, 12, 17, 22, 27, 32, 36, 4, 5, 8, 9, 10, 13, 14, 15];
        for n in 1..=16 {
            let Planned(plan) = parse_mode(&desc, &format!("whole:{n}")).unwrap() else {
                panic!()
            };
            for (i, &owner) in plan.0.iter().enumerate() {
                assert_eq!(
                    owner,
                    if order[..n].contains(&i) {
                        RemoteWholeLayer
                    } else {
                        Local
                    }
                );
            }
        }
    }

    #[test]
    fn canonical_wire_matches_fp32_and_local_bits() {
        use std::os::unix::net::UnixStream;
        use weights::DenseQuantMode::Q8;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wire.gguf");
        let s = super::super::mini::wire_fixture(&path);
        let load = |owner, worker| {
            let mut plan = FleetPlan([Local; 41]);
            plan.0[3] = owner;
            let mut node =
                Node::load(&path, 512, u64::MAX, Planned(Arc::new(plan)), worker, s, Q8).unwrap();
            Arc::get_mut(&mut node.engine.graph.shared).unwrap().batch = 512;
            node
        };
        let reference = load(Local, false);
        let mut reference_cache = reference.engine.graph.shared.lock().unwrap();
        for owner in [RemoteWholeLayer, SplitAt(8)] {
            let mut a = load(owner, false);
            let mut b = load(owner, true);
            let (client, server) = UnixStream::pair().unwrap();
            let worker = std::thread::spawn(move || b.serve(Link::new(server, [8; 32], true)));
            let fleet = a.connect(Link::new(client, [8; 32], false)).unwrap();
            let shared = fleet.engine.shared();
            let mut arena = shared.lock().unwrap();
            let peer = fleet.engine.graph.remote.as_mut().unwrap();

            for n in [1, 4, 8, 64, 512] {
                let routes = Routes {
                    ids: (0..10 * n).map(|i| (i * 7 + i / 10 * 3) % 16).collect(),
                    weights: (0..10 * n)
                        .map(|i| ((i * 17) % 31 + 1) as f32 / 71.)
                        .collect(),
                    latent: (0..n)
                        .map(|i| {
                            (0..768)
                                .map(|j| {
                                    if j < 32 {
                                        0.
                                    } else {
                                        ((i * 79 + j * 13) % 257) as f32 / 67. - 1.9
                                    }
                                })
                                .collect()
                        })
                        .collect(),
                };
                let inputs = Input::batch(&routes.latent, true);
                let run = |cache: &mut Cache, owned| {
                    if n <= 8 {
                        Ok(routed(
                            cache,
                            3,
                            &routes.ids,
                            &inputs,
                            &mut Default::default(),
                            owned,
                        ))
                    } else {
                        crate::graph::stream_outputs(
                            &shared.plan.blocks[3].1,
                            3,
                            cache,
                            &routes,
                            &inputs,
                            &mut Default::default(),
                            None,
                            #[cfg(feature = "npu-prefill")]
                            None,
                            owned,
                        )
                    }
                };
                let expected = weighted_routed_sum(
                    run(&mut reference_cache.cache, 0..s.experts).unwrap(),
                    &routes.weights,
                );
                assert!(expected.iter().flatten().any(|&v| v != 0.));
                for compact in [false, true] {
                    let fp32 = Input::batch(&routes.latent, false);
                    let wire = if compact { &inputs } else { &fp32 };
                    assert_eq!(
                        matches!(
                            expert_request(3, vec![], &routes.latent[..1], &wire[..1]),
                            CompactExpertReq { .. }
                        ),
                        compact
                    );
                    let actual = if n <= 8 {
                        peer.evaluate(
                            3,
                            &routes.ids,
                            &routes.weights,
                            &routes.latent,
                            wire,
                            |first| (vec![], run(&mut arena.cache, 0..first).unwrap()),
                        )
                        .unwrap()
                        .1
                    } else {
                        peer.wide(3, &routes, wire, |owned| run(&mut arena.cache, owned))
                            .unwrap()
                    };
                    assert_eq!(actual.len(), n);
                    for (i, (got, want)) in actual.iter().zip(&expected).enumerate() {
                        assert_eq!(got.len(), 768);
                        for (j, (x, y)) in got.iter().zip(want).enumerate() {
                            assert_eq!(
                                x.to_bits(),
                                y.to_bits(),
                                "{owner:?} B={n} compact={compact} [{i},{j}]"
                            );
                        }
                    }
                }
            }
            drop(arena);
            fleet.close().unwrap();
            worker.join().unwrap().unwrap();
        }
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
    fn request_falls_back_on_missing_or_different_pack() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("copy.gguf");
        let mut plain = mini::stage_fixture(&path);
        let s = plain.graph.s;
        let node = |worker| {
            Node::load(
                &path,
                32,
                32 << 30,
                LayerSplit { split: 20 },
                worker,
                s,
                Bf16,
            )
            .unwrap()
        };
        let mut a = node(false);
        // Sparse zero records with valid digests, as in write_mini_pack.
        use crate::stq::Rate;
        let write = |version: u8, rate: Rate| {
            let mut index = b"OXSTQ1\0\x01".to_vec();
            index[5] = version;
            index.extend(plain.graph.shared.plan.checkpoint_fingerprint);
            let count: usize = plain
                .graph
                .shared
                .plan
                .blocks
                .iter()
                .map(|(_, w)| w.experts.len())
                .sum();
            let size = 2 * NANO.latent * NANO.hidden / 512 * rate.tile();
            let digest = blake3::hash(&vec![0; size]);
            for _ in 0..count {
                index.push(rate as u8);
                index.extend(digest.as_bytes());
            }
            index.extend(blake3::hash(&index).as_bytes());
            let mut f = std::fs::File::create(path.with_extension("oxstq")).unwrap();
            f.write_all(&index).unwrap();
            f.set_len((index.len() + size * count) as u64).unwrap();
        };
        write(b'2', Rate::Two);
        let (files, desc) = Files::open(&path).unwrap();
        let meta = files
            .partition(&desc, s, false, Bf16, 20..41, None)
            .unwrap();
        let fixed = meta.bytes + 32 * crate::KV_BYTES + RESERVE;
        let stride = (s.latent * s.hidden / 32 * 34) as u64;
        let limited = |slots| {
            Node::load(
                &path,
                32,
                fixed + slots * stride,
                LayerSplit { split: 20 },
                true,
                s,
                Bf16,
            )
        };
        assert!(limited(80u64).is_err());
        let stage = limited(128u64).unwrap();
        assert!(stage.streaming && stage.sidecar.digest.is_some());
        drop(stage);
        let id = a.sidecar.attach(&a.engine).unwrap();
        std::fs::remove_file(path.with_extension("oxstq")).unwrap();
        let missing = node(true);
        write(b'1', Rate::Two);
        let mut different = node(true);
        assert_ne!(id, different.sidecar.attach(&different.engine).unwrap());
        std::fs::remove_file(path.with_extension("oxstq")).unwrap();
        write(b'2', Rate::Three);
        let mut rates = node(true);
        assert_ne!(id, rates.sidecar.attach(&rates.engine).unwrap());
        std::fs::remove_file(path.with_extension("oxstq")).unwrap();
        for mut b in [missing, different, rates] {
            let (client, server) = UnixStream::pair().unwrap();
            let worker = std::thread::spawn(move || {
                b.serve(Link::new(server, [6; 32], true)).unwrap();
                assert_eq!(b.engine.graph.stats.stq_routes, 0);
            });
            let mut fleet = a.connect(Link::new(client, [6; 32], false)).unwrap();
            assert!(!fleet.begin_request(true).unwrap());
            plain.reset();
            assert_eq!(
                bits(&plain.prefill(&[1, 2]).unwrap()),
                bits(&fleet.prefill(&[1, 2]).unwrap())
            );
            assert_eq!(
                bits(&plain.decode(3).unwrap()),
                bits(&fleet.verify(&[3]).unwrap()[0])
            );
            assert!(fleet.begin_request(false).is_err());
            fleet.commit(1).unwrap();
            assert_eq!(fleet.engine.graph.stats.stq_routes, 0);
            fleet.close().unwrap();
            worker.join().unwrap();
        }
    }

    // testkit pads the miniature 32-wide latents for production STQ kernels.
    #[cfg(feature = "testkit")]
    #[test]
    fn stq2_live_stage_parity() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("copy.gguf");
        let pack = path.with_extension("oxstq");
        let mut plain = mini::stage_fixture(&path);
        let s = plain.graph.s;
        crate::stq::write_mini_pack(&pack, &plain.graph.shared.plan, crate::stq::Format::Stq2);
        plain.attach_fast_stq(&pack).unwrap();
        let node = |worker| {
            Node::load(
                &path,
                32,
                32 << 30,
                LayerSplit { split: 20 },
                worker,
                s,
                Bf16,
            )
            .unwrap()
        };
        let mut a = node(false);
        let mut b = node(true);
        for ahead in [false, true] {
            a.spec_ahead = ahead;
            let (client, server) = UnixStream::pair().unwrap();
            let worker = std::thread::spawn(move || {
                b.serve(Link::new(server, [7; 32], true)).unwrap();
                assert_eq!(b.engine.graph.stats.stq_routes, 0);
                b
            });
            let mut fleet = a.connect(Link::new(client, [7; 32], false)).unwrap();
            let mut baseline = vec![];
            for fast in [false, true, false] {
                assert_eq!(fleet.begin_request(fast).unwrap(), fast);
                assert!(fleet.tokens().is_empty());
                plain.reset();
                plain.begin_request();
                let prompt = [2, 3, 1];
                let row = plain.prefill(&prompt).unwrap();
                assert_eq!(bits(&row), bits(&fleet.prefill(&prompt).unwrap()));
                assert_eq!(fleet.engine.graph.stats.stq_routes, 0);
                plain.set_fast_stq_decode(fast);
                let mut seed = winner(&row);
                let mut actual = vec![];
                for _ in 0..3 {
                    let target = plain.decode(seed).unwrap();
                    let next = winner(&target);
                    if let Some(a) = &mut fleet.ahead {
                        a.source = Some(vec![seed, next]);
                    }
                    let got = fleet.verify(&[seed]).unwrap();
                    assert_eq!(bits(&target), bits(&got[0]));
                    assert_eq!(winner(&got[0]), next);
                    actual.push(bits(&got[0]));
                    fleet.commit(1).unwrap();
                    seed = next;
                }
                if ahead {
                    assert_eq!(fleet.ahead.as_ref().unwrap().reused, 2);
                }
                fleet.verify(&[seed, 1]).unwrap();
                fleet.commit(0).unwrap();
                assert_eq!(
                    fleet.greedy(&[seed]).unwrap(),
                    (1, winner(&plain.decode(seed).unwrap()))
                );
                assert_eq!(fleet.tokens(), plain.tokens());
                assert_eq!(fleet.engine.graph.stats.stq_routes > 0, fast);
                if baseline.is_empty() {
                    baseline = actual;
                } else if fast {
                    assert_ne!(baseline, actual);
                } else {
                    assert_eq!(baseline, actual);
                }
            }
            fleet.close().unwrap();
            b = worker.join().unwrap();
        }
    }
    #[test]
    fn spec_ahead_plain_parity() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("copy.gguf");
        let mut plain = mini::stage_fixture(&path);
        let s = plain.graph.s;
        let node = |worker| {
            Node::load(
                &path,
                32,
                32 << 30,
                LayerSplit { split: 20 },
                worker,
                s,
                Bf16,
            )
            .unwrap()
        };
        let mut a = node(false);
        a.spec_ahead = true;
        let mut b = node(true);
        for sampled in [false, true] {
            for hits in [0, 4, 8] {
                plain.reset();
                let (client, server) = UnixStream::pair().unwrap();
                let worker = std::thread::spawn(move || {
                    b.engine.trace = Some(vec![]);
                    b.serve(Link::new(server, [5; 32], true)).unwrap();
                    b
                });
                let mut fleet = a.connect(Link::new(client, [5; 32], false)).unwrap();
                let prompt = [2, 3];
                let row = plain.prefill(&prompt).unwrap();
                assert_eq!(bits(&row), bits(&fleet.prefill(&prompt).unwrap()));
                let choose = |row: &Row, i: usize| {
                    if !sampled {
                        return winner(row);
                    }
                    let max = row[winner(row) as usize];
                    let weights: Vec<_> = row
                        .iter()
                        .map(|x| (f64::from(x - max) / 0.8).exp())
                        .collect();
                    let mut u = ((i * 37 + 17) % 101) as f64 / 101. * weights.iter().sum::<f64>();
                    weights
                        .iter()
                        .position(|w| {
                            u -= w;
                            u < 0.
                        })
                        .unwrap() as u32
                };
                let mut id = choose(&row, 0);
                let mut expected = Vec::new();
                for i in 0..9 {
                    let target = plain.decode(id).unwrap();
                    let next = choose(&target, i + 1);
                    let hit = hits == 8 || (hits == 4 && i % 2 == 0);
                    // Control only the suffix source, never the computed state or reply.
                    let copy = if hit {
                        next
                    } else {
                        (next + 1) % s.vocab as u32
                    };
                    fleet.ahead.as_mut().unwrap().source = Some(vec![id, copy]);
                    if sampled {
                        let row = fleet.verify(&[id]).unwrap().pop().unwrap();
                        assert_eq!(bits(&target), bits(&row));
                        assert_eq!(choose(&row, i + 1), next);
                        fleet.commit(1).unwrap();
                    } else {
                        assert_eq!(fleet.greedy(&[id]).unwrap(), (1, next));
                        expected.push(bits(&target));
                    }
                    assert_eq!(fleet.tokens(), plain.tokens());
                    id = next;
                }
                assert_eq!(fleet.ahead.as_ref().unwrap().reused, hits);
                // Abandon a sampled window and verify the genuine continuation.
                fleet.verify(&[id, 1]).unwrap();
                fleet.commit(0).unwrap();
                assert_eq!(
                    bits(&fleet.verify(&[id]).unwrap()[0]),
                    bits(&plain.decode(id).unwrap())
                );
                fleet.commit(1).unwrap();
                fleet.close().unwrap();
                b = worker.join().unwrap();
                assert_eq!(
                    b.engine
                        .trace
                        .as_ref()
                        .unwrap()
                        .iter()
                        .map(bits)
                        .collect::<Vec<_>>(),
                    expected
                );
            }
        }
    }

    // The tiny fixture fits one request in a single Link buffered read.
    struct Lan(UnixStream);
    impl Read for Lan {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = self.0.read(buf)?;
            std::thread::sleep(std::time::Duration::from_micros(1780));
            Ok(n)
        }
    }
    impl Write for Lan {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            std::thread::sleep(std::time::Duration::from_micros(1780));
            self.0.write(buf)
        }
        fn flush(&mut self) -> io::Result<()> {
            self.0.flush()
        }
    }

    #[test]
    #[ignore = "wall-clock two-task LAN benchmark"]
    fn spec_ahead_lan() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lan.gguf");
        let mut plain = mini::stage_fixture(&path);
        let s = plain.graph.s;
        let mut seed = winner(&plain.prefill(&[2, 3]).unwrap());
        let mut sequence = vec![seed];
        for _ in 0..24 {
            seed = winner(&plain.decode(seed).unwrap());
            sequence.push(seed);
        }
        for width in [1, 2] {
            for mode in ["sequential", "stagger", "ahead"] {
                let node = |worker| {
                    Node::load(
                        &path,
                        32,
                        32 << 30,
                        LayerSplit { split: 20 },
                        worker,
                        s,
                        Bf16,
                    )
                    .unwrap()
                };
                let mut a = node(false);
                a.spec_ahead = mode == "ahead";
                let mut b = node(true);
                let (client, server) = UnixStream::pair().unwrap();
                let worker = std::thread::spawn(move || {
                    b.serve(Link::new(Lan(server), [5; 32], true)).unwrap();
                    b.intervals
                });
                let mut fleet = a.connect(Link::new(client, [5; 32], false)).unwrap();
                fleet.stagger = mode == "stagger";
                assert_eq!(winner(&fleet.prefill(&[2, 3]).unwrap()), sequence[0]);
                let start = Instant::now();
                for pair in sequence.windows(width + 1).step_by(width) {
                    assert_eq!(fleet.greedy(&pair[..width]).unwrap(), (width, pair[width]));
                }
                let wall = start.elapsed();
                let ahead = fleet.ahead.take();
                fleet.close().unwrap();
                let remote = worker.join().unwrap();
                eprintln!("width={width} {mode} {wall:?}");
                if let Some(a) = ahead {
                    assert_eq!(a.intervals.len(), remote.len());
                    // A tiny optimized stage can finish during outbound transit.
                    // Check dispatch order separately from measured CPU overlap.
                    assert!(a
                        .intervals
                        .iter()
                        .zip(&remote)
                        .any(|((start, _), (_, done))| start < done));
                    let overlap: std::time::Duration = a
                        .intervals
                        .iter()
                        .zip(remote)
                        .map(|(&(x, y), (u, v))| y.min(v).saturating_duration_since(x.max(u)))
                        .sum();
                    eprintln!(
                        "overlap {overlap:?}, reused {}/{}",
                        a.reused,
                        a.intervals.len() - 1
                    );
                    assert_eq!(a.reused, a.intervals.len() - 1);
                }
            }
        }
    }

    #[test]
    fn settled_and_staggered_logits_and_exchanges() {
        for (split, stagger, ahead) in [(20, false, false), (21, true, false), (20, false, true)] {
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
            let full = files.partition(&desc, s, false, Bf16, 0..41, None).unwrap();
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
            fleet.ahead = ahead.then(|| Ahead::new(1));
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
                if let Some(a) = &mut fleet.ahead {
                    let mut source = inputs.clone();
                    source.push(next);
                    a.source = Some(source);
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
            if let Some(a) = &fleet.ahead {
                assert_eq!(a.reused, 1);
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
        cancel_and_reconnect(false);
    }

    #[test]
    fn cancel_spec_ahead_then_reconnect() {
        cancel_and_reconnect(true);
    }

    fn cancel_and_reconnect(ahead: bool) {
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
        a.spec_ahead = ahead;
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
        assert_eq!(fleet.ahead.as_ref().map(|a| a.epoch), ahead.then_some(1));
        fleet.prefill(&[2, 3]).unwrap();
        fleet.set_cancel(Some(flag));
        frames.store(0, Relaxed);
        assert!(fleet.greedy(&[1, 2]).unwrap_err().contains("cancelled"));
        assert_eq!(fleet.tokens(), &[2, 3]);
        assert!(fleet.verify(&[1]).is_err());
        drop(fleet);
        let mut fleet = a.connect(Link::new(fresh, [2; 32], false)).unwrap();
        assert_eq!(fleet.ahead.as_ref().map(|a| a.epoch), ahead.then_some(2));
        assert!(fleet.tokens().is_empty());
        assert_eq!(
            bits(&fleet.prefill(&[2, 3, 1]).unwrap()),
            bits(&plain.prefill(&[2, 3, 1]).unwrap())
        );
        fleet.close().unwrap();
        worker.join().unwrap();
    }
}
