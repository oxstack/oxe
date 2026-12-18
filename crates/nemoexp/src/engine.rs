use super::{
    cache::Cache,
    graph::{replay, Gdp, Graph, Journal},
    weights::{self, Plan},
    Batch, Result, Row, Shape, NANO,
};
use std::path::Path;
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
}
fn pool() -> Result<std::sync::Arc<rayon::ThreadPool>> {
    let n = match std::env::var("OXE_NEMO_THREADS") {
        Ok(v) => v
            .parse()
            .ok()
            .filter(|n| (1..=64).contains(n))
            .ok_or("expected OXE_NEMO_THREADS=1..64")?,
        Err(_) => std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(64),
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(|i| format!("nano-cpu-{i}"))
        .build()
        .map(std::sync::Arc::new)
        .map_err(|e| e.to_string())
}
pub struct Engine {
    pool: std::sync::Arc<rayon::ThreadPool>,
    graph: Graph,
    ctx: usize,
    tokens: Vec<u32>,
    last: Row,
    bank: Vec<Gdp>,
    scratch: Vec<Gdp>,
    window: Option<Window>,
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
impl Engine {
    pub fn open(path: &Path, ctx: usize, available: u64) -> Result<Self> {
        let pool = pool()?;
        let (plan, slots) = pool.install(|| weights::load(path, ctx, available))?;
        Self::new(plan, NANO, ctx, slots, pool)
    }
    pub(crate) fn new(
        plan: Plan,
        s: Shape,
        ctx: usize,
        slots: usize,
        pool: std::sync::Arc<rayon::ThreadPool>,
    ) -> Result<Self> {
        let mut kv = Vec::new();
        for (block, _) in &plan.blocks {
            let mut cache = super::graph::Kv::default();
            if block.mixer == super::descriptor::Mixer::Dsa {
                cache.reserve(s, ctx)?
            }
            kv.push(cache);
        }
        Ok(Self {
            pool,
            graph: Graph {
                stats: Default::default(),
                plan,
                s,
                kv,
                cache: Cache::new(s, slots)?,
                warm: None,
            },
            ctx,
            tokens: vec![],
            last: vec![],
            bank: vec![Gdp::default(); 40],
            scratch: vec![],
            window: None,
            depth: 3,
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
        self.graph.cache.profile()
    }
    pub fn preload(&mut self, profile: &[u8]) -> Result<usize> {
        let data = profile
            .strip_prefix(b"NEMOLF01")
            .ok_or("unknown Nano profile")?;
        let n = self.graph.s.experts;
        if !data.len().is_multiple_of(8) || data.len() > 41 * n * 8 {
            return Err("bad Nano profile size".into());
        }
        let mut jobs = vec![];
        let mut seen = vec![false; 41 * n];
        for record in data.as_chunks::<8>().0 {
            let [key, count] = record.as_chunks::<4>().0 else {
                unreachable!()
            };
            let k = u32::from_le_bytes(*key) as usize;
            let expert = self
                .graph
                .plan
                .blocks
                .get(k / n)
                .and_then(|(_, w)| w.experts.get(k % n))
                .ok_or("invalid Nano expert")?;
            if std::mem::replace(&mut seen[k], true) {
                return Err("duplicate Nano expert".into());
            }
            if jobs.len() < self.graph.cache.capacity() {
                jobs.push((k, u32::from_le_bytes(*count), expert.clone()))
            }
        }
        self.graph.cache.preload(&jobs)?;
        Ok(jobs.len())
    }
    pub fn hint(&self) -> Vec<u8> {
        self.graph.cache.hint()
    }
    pub fn warm(&mut self, hint: &[u8]) -> Result<()> {
        if !hint.len().is_multiple_of(4) {
            return Err("invalid Nano hotset length".into());
        }
        let s = self.graph.s;
        let mut jobs = vec![];
        for bytes in hint
            .as_chunks::<4>()
            .0
            .iter()
            .take(self.graph.cache.capacity())
        {
            let k = u32::from_le_bytes(*bytes) as usize;
            let expert = self
                .graph
                .plan
                .blocks
                .get(k / s.experts)
                .and_then(|(_, w)| w.experts.get(k % s.experts))
                .ok_or("invalid Nano hotset")?;
            jobs.push((k, expert.clone()));
        }
        // The separate producer may block on a full queue without delaying
        // demand I/O. Dropping the receiver cancels outstanding warmup.
        let (tx, rx) = std::sync::mpsc::sync_channel(8);
        std::thread::Builder::new()
            .name("nano-warm".into())
            .spawn(move || {
                for (k, expert) in jobs {
                    let Ok(bytes) = expert.load(s) else { break };
                    if tx.send((k, bytes)).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| e.to_string())?;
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
        self.depth = 3;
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
            if self.graph.plan.compact {
                "q8_0"
            } else {
                "bf16"
            },
            self.graph.stats
        )
    }
    fn head(&mut self, h: &Batch) -> Result<Batch> {
        let start = std::time::Instant::now();
        let y = self.graph.plan.root.m["output"].apply(h);
        self.graph.stats.head += start.elapsed();
        if y.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite Nano logits".into());
        }
        Ok(y)
    }
    fn catch_up(&mut self, tokens: &[u32], h: &[Row]) -> Result<()> {
        let mut prev = Vec::with_capacity(tokens.len());
        let first = self.last.is_empty();
        if !first {
            prev.push(self.last.clone())
        }
        prev.extend_from_slice(&h[..tokens.len() - 1]);
        if !prev.is_empty() {
            self.graph
                .mtp(&tokens[usize::from(first)..], &prev, false)?;
        }
        self.last.clone_from(&h[tokens.len() - 1]);
        self.tokens.extend_from_slice(tokens);
        Ok(())
    }
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Row> {
        self.pool.clone().install(|| self.prefill_inner(tokens))
    }
    fn prefill_inner(&mut self, tokens: &[u32]) -> Result<Row> {
        self.check(tokens)?;
        self.window = None;
        for t in tokens.chunks(8) {
            let mut journal = Journal::new();
            journal.resize_with(40, Vec::new);
            let h = match self.graph.trunk(t, &mut self.bank, &mut journal) {
                Ok(h) => h,
                Err(e) => {
                    self.reset();
                    return Err(e);
                }
            };
            self.catch_up(t, &h)?;
        }
        self.head(&vec![self.last.clone()])
            .map(|mut rows| rows.pop().unwrap())
    }
    pub fn burst(&mut self, token: u32, copy: &[u32], limit: usize) -> Result<(Vec<u32>, Batch)> {
        self.pool
            .clone()
            .install(|| self.burst_inner(token, copy, limit))
    }
    fn burst_inner(&mut self, token: u32, copy: &[u32], limit: usize) -> Result<(Vec<u32>, Batch)> {
        self.check(&[token])?;
        let base = self.tokens.len();
        let room = (self.ctx - base - 1).min(7).min(limit);
        let mut t = vec![token];
        if !copy.is_empty() {
            t.extend_from_slice(&copy[..copy.len().min(room)])
        } else if !self.last.is_empty() {
            let mut h = vec![self.last.clone()];
            let result = (|| -> Result<()> {
                for _ in 0..room.min(self.depth) {
                    h = self.graph.mtp(&t[t.len() - 1..], &h, true)?;
                    let row = self.head(&h)?.pop().unwrap();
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
        self.scratch.clone_from(&self.bank);
        let mut journal = Journal::new();
        journal.resize_with(40, Vec::new);
        let verified = self
            .graph
            .trunk(&t, &mut self.scratch, &mut journal)
            .and_then(|h| Ok((self.head(&h)?, h)));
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
            self.scratch.clone_from(&self.bank);
            replay(
                &self.graph.plan,
                self.graph.s,
                &mut self.scratch,
                &journal,
                keep,
            );
        }
        // A full accept only swaps bank ownership. Keep the original available
        // until the server has checked stop strings, EOS and its output limit.
        std::mem::swap(&mut self.bank, &mut self.scratch);
        self.catch_up(&t[..keep], &h)?;
        self.window = Some(Window {
            base,
            journal,
            hidden: h,
        });
        rows.truncate(keep);
        Ok((t[1..keep].to_vec(), rows))
    }
    pub fn rewind(&mut self, keep: usize) -> Result<()> {
        self.pool.clone().install(|| self.rewind_inner(keep))
    }
    fn rewind_inner(&mut self, keep: usize) -> Result<()> {
        let w = self.window.take().ok_or("no provisional Nano burst")?;
        if keep == 0 || keep > self.tokens.len() - w.base {
            return Err("invalid burst length".into());
        }
        self.truncate(w.base + keep);
        self.bank.clone_from(&self.scratch);
        replay(
            &self.graph.plan,
            self.graph.s,
            &mut self.bank,
            &w.journal,
            keep,
        );
        self.last.clone_from(&w.hidden[keep - 1]);
        Ok(())
    }
}

#[cfg(test)]
#[path = "mini.rs"]
mod mini;
