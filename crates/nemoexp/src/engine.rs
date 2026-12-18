use super::{
    cache::Cache,
    graph::{replay, Gdp, Graph, Journal},
    weights::{self, Plan},
    Batch, Result, Row, Shape, NANO,
};
use std::{
    path::Path,
    sync::{Arc, Mutex},
};
use weights::{CHUNK, KV_BYTES, RESERVE};

/// Shared weights and one LFU arena. Lock before entering Rayon so a
/// nested parallel job cannot block a worker on its own cache.
pub struct NemoShared {
    pub(crate) plan: Plan,
    pool: Arc<rayon::ThreadPool>,
    shape: Shape,
    ctx: usize,
    grow: bool,
    arena: Mutex<Arena>,
    available: fn() -> Option<u64>,
}
impl NemoShared {
    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Arena>> {
        self.arena.lock().map_err(|_| "Nano cache poisoned".into())
    }
    /// Start an empty sequence without loading another copy of the model.
    pub fn new_session(self: &Arc<Self>) -> Result<NemoSession> {
        let mut arena = self.lock()?;
        let bytes = SESSION + weights::initial(self.ctx, self.grow) as u64 * KV_BYTES;
        arena.charge(bytes, self.available)?;
        let result = NemoSession::empty(self.clone());
        if result.is_err() {
            arena.release(bytes, self.available);
        }
        result
    }
}
struct Arena {
    cache: Cache,
    budget: u64,
    charged: u64,
}
const INITIAL_DEPTH: usize = 3;
const SLOT: u64 = (NANO.latent * NANO.hidden / 32 * 34) as u64;
// Two GDP banks, the rollback journal, logits and warmup queue.
const SESSION: u64 = 128 << 20;

impl Arena {
    fn release(&mut self, bytes: u64, available: fn() -> Option<u64>) {
        self.charged -= bytes;
        let limit = (self.budget - self.charged) / SLOT;
        if limit > self.cache.capacity() as u64 {
            if let Some(live) = available() {
                let spare = live.saturating_sub(RESERVE + self.cache.unused_bytes());
                let target = limit.min(self.cache.capacity() as u64 + spare / SLOT);
                self.cache.restore_capacity(target as usize);
            }
        }
    }
    fn charge(&mut self, bytes: u64, available: fn() -> Option<u64>) -> Result<()> {
        let remaining = self
            .budget
            .saturating_sub(self.charged)
            .saturating_sub(bytes);
        let live = || available().ok_or("cannot determine Nano memory headroom");
        let needed = RESERVE + bytes;
        let free = live()?;
        let deficit = (needed + self.cache.unused_bytes()).saturating_sub(free);
        let target = (remaining / SLOT)
            .min((self.cache.capacity() as u64).saturating_sub(deficit.div_ceil(SLOT)));
        self.cache.shrink(target as usize)?;
        if live()? < needed + self.cache.unused_bytes() {
            return Err("insufficient MemAvailable for Nano session or KV growth".into());
        }
        self.charged += bytes;
        Ok(())
    }
}
pub type Engine = NemoSession;

pub struct Snapshot {
    gdp: Vec<Gdp>,
    tokens: Vec<u32>,
    last: Row,
}
impl Snapshot {
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}
struct Window {
    base: usize,
    journal: Journal,
    hidden: Batch,
    previous: Row,
}
fn pool(cpus: Option<&str>) -> Result<Arc<rayon::ThreadPool>> {
    #[cfg(target_os = "linux")]
    let mask = cpus
        .map(crate::affinity::Mask::parse)
        .transpose()
        .map_err(|e| format!("--oxe-cpus: {e}"))?;
    #[cfg(target_os = "linux")]
    let count = mask.map(crate::affinity::Mask::count);
    #[cfg(not(target_os = "linux"))]
    let count = {
        let _ = cpus;
        None::<usize>
    };
    let n = match std::env::var("OXE_NEMO_THREADS") {
        Ok(v) => v
            .parse()
            .ok()
            .filter(|n| (1..=64).contains(n))
            .ok_or("expected OXE_NEMO_THREADS=1..64")?,
        Err(_) => count
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from))
            .min(64),
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(|i| format!("nano-cpu-{i}"))
        .build()
        .map_err(|e| e.to_string())?;
    #[cfg(target_os = "linux")]
    if let Some(mask) = mask {
        mask.bind(&pool)?;
    }
    Ok(Arc::new(pool))
}
/// One independent sequence, including tentative MTP and replay state.
pub struct NemoSession {
    warm_worker: Option<std::thread::JoinHandle<()>>,
    reserved: usize,
    graph: Graph,
    ctx: usize,
    tokens: Vec<u32>,
    last: Row,
    bank: Vec<Gdp>,
    scratch: Vec<Gdp>,
    window: Option<Window>,
    draft_vocab: usize,
    depth: usize,
    counts: (u64, u64),
}
fn winner(row: &[f32]) -> u32 {
    let mut best = 0;
    for i in 1..row.len() {
        if row[i] > row[best] {
            best = i
        }
    }
    best as u32
}
impl NemoSession {
    pub fn open(path: &Path, ctx: usize, available: u64) -> Result<Self> {
        Self::open_with_memory(path, ctx, available, false, INITIAL_DEPTH, system_available)
    }
    /// Supply a live memory probe that includes any process or cgroup limit.
    /// A missing reading refuses growth and additional sessions.
    pub fn open_with_memory(
        path: &Path,
        ctx: usize,
        available: u64,
        grow: bool,
        max_depth: usize,
        probe: fn() -> Option<u64>,
    ) -> Result<Self> {
        Self::open_with_cpus(path, ctx, available, grow, max_depth, probe, None)
    }
    pub fn open_with_cpus(
        path: &Path,
        ctx: usize,
        available: u64,
        grow: bool,
        max_depth: usize,
        probe: fn() -> Option<u64>,
        cpus: Option<&str>,
    ) -> Result<Self> {
        let pool = pool(cpus)?;
        let loaded = pool.install(|| weights::load(path, ctx, available, grow))?;
        Self::new(loaded, NANO, ctx, max_depth, pool, grow, probe)
    }
    pub(crate) fn new(
        (plan, slots): (Plan, usize),
        s: Shape,
        ctx: usize,
        max_depth: usize,
        pool: Arc<rayon::ThreadPool>,
        grow: bool,
        available: fn() -> Option<u64>,
    ) -> Result<Self> {
        let initial = weights::initial(ctx, grow) as u64 * KV_BYTES + SESSION;
        let cache = Cache::init(
            s,
            slots,
            Some(&plan),
            crate::cache::MtpSlots::configured(max_depth)?,
        )?;
        let shared = Arc::new(NemoShared {
            plan,
            pool,
            shape: s,
            ctx,
            grow,
            arena: Mutex::new(Arena {
                cache,
                budget: slots as u64 * SLOT + initial,
                charged: initial,
            }),
            available,
        });
        Self::empty(shared)
    }
    /// Clone the model handle so another thread can open independent chats.
    pub fn shared(&self) -> Arc<NemoShared> {
        self.graph.shared.clone()
    }
    fn empty(shared: Arc<NemoShared>) -> Result<Self> {
        let s = shared.shape;
        let ctx = shared.ctx;
        let reserved = weights::initial(ctx, shared.grow);
        let mut kv = Vec::new();
        for (block, _) in &shared.plan.blocks {
            let mut cache = super::graph::Kv::default();
            if block.mixer == super::descriptor::Mixer::Dsa {
                cache.reserve(s, reserved)?
            }
            kv.push(cache);
        }
        Ok(Self {
            warm_worker: None,
            graph: Graph {
                stats: Default::default(),
                shared,
                s,
                kv,
                warm: None,
                embeddings: Vec::with_capacity(8),
            },
            ctx,
            reserved,
            tokens: vec![],
            last: vec![],
            bank: vec![Gdp::default(); 40],
            scratch: vec![Gdp::default(); 40],
            draft_vocab: match std::env::var("OXE_NEMO_DRAFT_VOCAB").as_deref() {
                Ok(v) => match v
                    .parse::<usize>()
                    .map_err(|_| "invalid OXE_NEMO_DRAFT_VOCAB")?
                {
                    0 => s.vocab,
                    n => n.min(s.vocab),
                },
                Err(std::env::VarError::NotPresent) => 32768.min(s.vocab),
                Err(_) => return Err("invalid OXE_NEMO_DRAFT_VOCAB".into()),
            },
            window: None,
            depth: INITIAL_DEPTH,
            counts: (0, 0),
        })
    }
    pub fn context(&self) -> usize {
        self.ctx
    }
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    pub fn counters(&self) -> (u64, u64) {
        self.counts
    }
    pub fn profile(&self) -> Vec<u8> {
        self.graph.shared.arena.lock().unwrap().cache.profile()
    }
    pub fn preload(&mut self, profile: &[u8]) -> Result<usize> {
        let mut arena = self.graph.shared.lock()?;
        let data = profile
            .strip_prefix(b"NEMOLF01")
            .ok_or("unknown Nano profile")?;
        let n = self.graph.s.experts;
        if !data.len().is_multiple_of(8) || data.len() > 41 * n * 8 {
            return Err("bad Nano profile size".into());
        }
        let mut jobs = vec![];
        let mut seen = vec![false; 41 * n];
        let mut remaining = arena.cache.limits();
        for record in data.as_chunks::<8>().0 {
            let [key, count] = record.as_chunks::<4>().0 else {
                unreachable!()
            };
            let k = u32::from_le_bytes(*key) as usize;
            let expert = self
                .graph
                .shared
                .plan
                .blocks
                .get(k / n)
                .and_then(|(_, w)| w.experts.get(k % n))
                .ok_or("invalid Nano expert")?;
            if std::mem::replace(&mut seen[k], true) {
                return Err("duplicate Nano expert".into());
            }
            let budget = &mut remaining[arena.cache.partition(k)];
            if *budget > 0 {
                *budget -= 1;
                jobs.push((k, u32::from_le_bytes(*count), expert.clone()))
            }
        }
        arena.cache.preload(&jobs)?;
        Ok(jobs.len())
    }
    pub fn hint(&self) -> Vec<u8> {
        self.graph.shared.arena.lock().unwrap().cache.hint()
    }
    fn stop_warmup(&mut self) {
        // Unblock a producer waiting on a full queue before joining it.
        self.graph.warm = None;
        if let Some(worker) = self.warm_worker.take() {
            let _ = worker.join();
        }
    }
    pub fn warm(&mut self, hint: &[u8]) -> Result<()> {
        if !hint.len().is_multiple_of(4) {
            return Err("invalid Nano hotset length".into());
        }
        let s = self.graph.s;
        let mut jobs = vec![];
        let (sidecar, readers) = {
            let arena = self.graph.shared.lock()?;
            let mut remaining = arena.cache.limits();
            let mut seen = vec![false; 41 * s.experts];
            for bytes in hint.as_chunks::<4>().0.iter().take(41 * s.experts) {
                let k = u32::from_le_bytes(*bytes) as usize;
                let expert = self
                    .graph
                    .shared
                    .plan
                    .blocks
                    .get(k / s.experts)
                    .and_then(|(_, w)| w.experts.get(k % s.experts))
                    .ok_or("invalid Nano hotset")?;
                let budget = &mut remaining[arena.cache.partition(k)];
                if *budget > 0 && !std::mem::replace(&mut seen[k], true) {
                    *budget -= 1;
                    jobs.push((k, expert.clone()));
                }
            }
            (arena.cache.sidecar.clone(), arena.cache.readers.clone())
        };
        // The separate producer may block on a full queue without delaying
        // demand I/O. Dropping the receiver cancels outstanding warmup.
        let (tx, rx) = std::sync::mpsc::sync_channel(8);
        self.stop_warmup();
        #[cfg(target_os = "linux")]
        let io_mask = crate::affinity::Mask::io()?;
        let worker = std::thread::Builder::new()
            .name("nano-warm".into())
            .spawn(move || {
                use rayon::prelude::*;
                #[cfg(target_os = "linux")]
                if let Some(mask) = io_mask {
                    if let Err(e) = mask.pin() {
                        eprintln!("Nano warmup skipped: {e}");
                        return;
                    }
                }
                // One wave in flight. Keep blocking sends off the demand pool
                // and publish in hint order, even when reads finish out of order.
                let Some(sidecar) = sidecar else {
                    // Raw conversion stays on the producer, leaving demand workers free.
                    for (k, expert) in jobs {
                        let Ok(bytes) = crate::cache::load_hint(k, &expert, s, None) else {
                            return;
                        };
                        if tx.send((k, bytes)).is_err() {
                            return;
                        }
                    }
                    return;
                };
                for chunk in jobs.chunks(readers.current_num_threads()) {
                    let loaded = readers.install(|| {
                        chunk
                            .par_iter()
                            .map(|(k, expert)| {
                                crate::cache::load_hint(*k, expert, s, Some(&sidecar))
                            })
                            .collect::<Vec<_>>()
                    });
                    for ((k, _), result) in chunk.iter().zip(loaded) {
                        let Ok(bytes) = result else { return };
                        if tx.send((*k, bytes)).is_err() {
                            return;
                        }
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        self.warm_worker = Some(worker);
        self.graph.warm = Some(rx);
        Ok(())
    }
    fn truncate(&mut self, n: usize) {
        self.tokens.truncate(n);
        for (i, kv) in self.graph.kv.iter_mut().enumerate() {
            kv.truncate(self.graph.s, n.saturating_sub(usize::from(i == 40)))
        }
    }
    pub fn reset(&mut self) {
        self.truncate(0);
        self.last.clear();
        self.window = None;
        self.bank = vec![Gdp::default(); 40];
        self.depth = INITIAL_DEPTH;
    }
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            gdp: self.bank.clone(),
            tokens: self.tokens.clone(),
            last: self.last.clone(),
        }
    }
    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        if !self.tokens.starts_with(&s.tokens) {
            return Err("Nano snapshot no longer matches KV prefix".into());
        }
        self.truncate(s.tokens.len());
        self.window = None;
        self.last.clone_from(&s.last);
        self.bank.clone_from(&s.gdp);
        Ok(())
    }
    fn check(&self, t: &[u32]) -> Result<()> {
        if t.is_empty()
            || t.len() > self.ctx - self.tokens.len()
            || t.iter().any(|&id| id as usize >= self.graph.s.vocab)
        {
            return Err("invalid token or context exhausted".into());
        }
        Ok(())
    }
    pub fn begin_request(&mut self) {
        self.graph.stats = Default::default()
    }
    pub fn stats(&self) -> String {
        format!(
            "dense={} {}",
            self.graph.shared.plan.dense.name(),
            self.graph.stats
        )
    }
    fn head(&mut self, h: &Batch, rows: usize) -> Result<Batch> {
        let start = std::time::Instant::now();
        let y = self.graph.shared.plan.root.m["output"].prefix(h, rows);
        self.graph.stats.head += start.elapsed();
        if y.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite Nano logits".into());
        }
        Ok(y)
    }
    fn ensure(&mut self, arena: &mut Arena, additional: usize) -> Result<()> {
        let end = self.tokens.len() + additional;
        if end <= self.reserved {
            return Ok(());
        }
        let next = end.next_multiple_of(CHUNK).min(self.ctx);
        let bytes = (next - self.reserved) as u64 * KV_BYTES;
        arena.charge(bytes, self.graph.shared.available)?;
        for (kv, (block, _)) in self.graph.kv.iter_mut().zip(&self.graph.shared.plan.blocks) {
            if block.mixer == super::descriptor::Mixer::Dsa {
                if let Err(e) = kv.reserve(self.graph.s, next) {
                    arena.release(bytes, self.graph.shared.available);
                    return Err(e);
                }
            }
        }
        self.reserved = next;
        Ok(())
    }
    fn catch_up(&mut self, cache: &mut Cache, tokens: &[u32], h: &[Row]) -> Result<()> {
        let mut prev = Vec::with_capacity(tokens.len());
        let first = self.last.is_empty();
        if !first {
            prev.push(self.last.clone())
        }
        prev.extend_from_slice(&h[..tokens.len() - 1]);
        if !prev.is_empty() {
            self.graph
                .mtp(cache, &tokens[usize::from(first)..], &prev, false)?;
        }
        self.last.clone_from(&h[tokens.len() - 1]);
        self.tokens.extend_from_slice(tokens);
        Ok(())
    }
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Row> {
        self.check(tokens)?;
        let shared = self.graph.shared.clone();
        let mut arena = shared.lock()?;
        self.ensure(&mut arena, tokens.len())?;
        let cache = &mut arena.cache;
        shared.pool.install(|| self.prefill_inner(cache, tokens))
    }
    fn prefill_inner(&mut self, cache: &mut Cache, tokens: &[u32]) -> Result<Row> {
        self.window = None;
        for t in tokens.chunks(8) {
            let mut journal = Journal::new();
            journal.resize_with(40, Vec::new);
            let h = match self
                .graph
                .trunk(cache, t, &mut self.bank, &mut journal, None)
            {
                Ok(h) => h,
                Err(e) => {
                    self.reset();
                    return Err(e);
                }
            };
            if let Err(e) = self.catch_up(cache, t, &h) {
                self.reset();
                return Err(e);
            }
        }
        self.head(&vec![self.last.clone()], self.graph.s.vocab)
            .map(|mut rows| rows.pop().unwrap())
    }
    pub fn burst(&mut self, token: u32, copy: &[u32], limit: usize) -> Result<(Vec<u32>, Batch)> {
        self.check(&[token])?;
        let room = (self.ctx - self.tokens.len() - 1).min(7).min(limit);
        let draft = if copy.is_empty() {
            if self.last.is_empty() {
                0
            } else {
                self.depth
            }
        } else {
            copy.len()
        };
        let shared = self.graph.shared.clone();
        let mut arena = shared.lock()?;
        self.ensure(&mut arena, 1 + room.min(draft))?;
        let cache = &mut arena.cache;
        shared
            .pool
            .install(|| self.burst_inner(cache, token, copy, room))
    }
    fn burst_inner(
        &mut self,
        cache: &mut Cache,
        token: u32,
        copy: &[u32],
        room: usize,
    ) -> Result<(Vec<u32>, Batch)> {
        let base = self.tokens.len();
        let mut t = vec![token];
        if !copy.is_empty() {
            t.extend_from_slice(&copy[..copy.len().min(room)])
        } else if !self.last.is_empty() {
            let mut h = vec![self.last.clone()];
            let result = (|| -> Result<()> {
                for _ in 0..room.min(self.depth) {
                    h = self.graph.mtp(cache, &t[t.len() - 1..], &h, true)?;
                    let row = self.head(&h, self.draft_vocab)?.pop().unwrap();
                    let best = winner(&row);
                    let mass = row
                        .iter()
                        .map(|x| (*x - row[best as usize]).exp())
                        .sum::<f32>();
                    if mass > 5. {
                        break;
                    }
                    t.push(best);
                }
                Ok(())
            })();
            self.truncate(base);
            result?;
        }
        self.check(&t)?;
        self.window = None;

        let mut journal = Journal::new();
        journal.resize_with(40, Vec::new);
        let verified = self
            .graph
            .trunk(cache, &t, &mut self.scratch, &mut journal, Some(&self.bank))
            .and_then(|h| Ok((self.head(&h, self.graph.s.vocab)?, h)));
        let (mut rows, h) = match verified {
            Ok(v) => v,
            Err(e) => {
                self.truncate(base);
                return Err(e);
            }
        };
        let keep = 1 + t[1..]
            .iter()
            .zip(&rows)
            .take_while(|(id, row)| **id == winner(row))
            .count();
        self.counts.0 += (t.len() - 1) as u64;
        self.counts.1 += (keep - 1) as u64;
        if copy.is_empty() {
            self.graph.stats.drafted += (t.len() - 1) as u64;
            self.graph.stats.accepted += (keep - 1) as u64;
            self.depth = if keep < t.len() {
                keep.min(3)
            } else {
                (self.depth + 1).min(3)
            }
        }
        if keep < t.len() {
            self.truncate(base + keep);
            replay(
                &self.graph.shared.plan,
                self.graph.s,
                &mut self.scratch,
                &self.bank,
                &journal,
                keep,
            );
        }
        // A full accept only swaps bank ownership. Keep the original available
        // until the server has checked stop strings, EOS and its output limit.
        std::mem::swap(&mut self.bank, &mut self.scratch);
        let previous = self.last.clone();
        if let Err(e) = self.catch_up(cache, &t[..keep], &h) {
            std::mem::swap(&mut self.bank, &mut self.scratch);
            self.truncate(base);
            return Err(e);
        }
        self.window = Some(Window {
            base,
            journal,
            hidden: h,
            previous,
        });
        rows.truncate(keep);
        Ok((t[1..keep].to_vec(), rows))
    }
    pub fn rewind(&mut self, keep: usize) -> Result<()> {
        self.shared().pool.install(|| self.rewind_inner(keep))
    }
    fn rewind_inner(&mut self, keep: usize) -> Result<()> {
        let w = self.window.take().ok_or("no provisional Nano burst")?;
        if keep > self.tokens.len() - w.base {
            return Err("invalid burst length".into());
        }
        self.truncate(w.base + keep);
        if keep == 0 {
            std::mem::swap(&mut self.bank, &mut self.scratch);
            self.last = w.previous;
            return Ok(());
        }
        replay(
            &self.graph.shared.plan,
            self.graph.s,
            &mut self.bank,
            &self.scratch,
            &w.journal,
            keep,
        );
        self.last.clone_from(&w.hidden[keep - 1]);
        Ok(())
    }
}

fn system_available() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    text.lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}
impl Drop for NemoSession {
    fn drop(&mut self) {
        self.stop_warmup();
        self.graph.kv.clear();
        if let Ok(mut arena) = self.graph.shared.lock() {
            arena.release(
                SESSION + self.reserved as u64 * KV_BYTES,
                self.graph.shared.available,
            );
        }
    }
}

#[cfg(any(test, feature = "testkit"))]
#[path = "mini.rs"]
pub(crate) mod mini;
