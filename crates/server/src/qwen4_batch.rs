//! Experimental strict CPU forest and multi-root coordinator for one trusted, shared prompt. A live
//! batch owns the engine, so no cache, snapshot or mode change can race it.
#[cfg(feature = "flash")]
use super::{Engine, FastMode, Qwen4Engine};
use crate::engine::{EngineError, Result};
use crate::sampling::Sampler;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

#[path = "qwen4_slots.rs"]
mod slots;
#[cfg(feature = "flash")]
pub use slots::*;

const MAX: usize = 8;
const WIDTH: usize = 25;
#[cfg(feature = "flash")]
const _: () = assert!(WIDTH == qwen4exp::mtp_graph::MAX_VERIFY);

fn error(s: &str) -> EngineError {
    EngineError(s.into())
}

/// Identity is allocation based. A late cancel can never address a recycled lane.
#[derive(Clone)]
pub struct Slot(Arc<AtomicBool>);
impl Slot {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }
    fn live(&self) -> bool {
        !self.0.load(Ordering::Acquire)
    }
}

// A segmented snapshot is tensor-major within each page. Keep completed
// pages immutable so advancing one position only serializes the last page.
const PAGE: usize = 64;

fn pages(start: usize, end: usize) -> impl Iterator<Item = (usize, usize)> {
    (start..end)
        .step_by(PAGE)
        .map(move |lo| (lo, lo.saturating_add(PAGE).min(end)))
}

#[cfg(feature = "flash")]
struct Delta {
    recurrent: Vec<u8>,
    kv: Vec<u8>,
}

pub struct Qwen4SlotState {
    id: Slot,
    #[cfg(feature = "flash")]
    path: Vec<i32>,
    #[cfg(feature = "flash")]
    delta: Option<Delta>,
    sampler: Sampler,
}

impl Qwen4SlotState {
    fn in_use(&self) -> bool {
        self.id.live() && Arc::strong_count(&self.id.0) > 1
    }
}

// Intern (parent, token), never just token. Parent indices are topological
// and the graph derives positions and causal masks from ancestry.
#[derive(Default)]
struct Tree {
    tokens: Vec<i32>,
    parents: Vec<i32>,
    leaves: [usize; MAX],
}
impl Tree {
    fn insert(&mut self, lane: usize, path: impl Iterator<Item = i32>, cap: usize) -> bool {
        let mut parent = -1;
        for token in path {
            let next = self
                .tokens
                .iter()
                .zip(&self.parents)
                .position(|(&t, &p)| (t, p) == (token, parent))
                .unwrap_or(self.tokens.len());
            if next == self.tokens.len() {
                if next >= cap || (parent == -1 && next != 0) {
                    return false;
                }
                self.tokens.push(token);
                self.parents.push(parent);
            }
            parent = next as i32;
            self.leaves[lane] = next;
        }
        true
    }
}

#[derive(Debug)]
pub struct Budget {
    pub slots: usize,
    pub shared_bytes: usize,
    pub per_slot_bytes: usize,
}

#[allow(clippy::too_many_arguments)]
fn admission(
    setting: &str,
    available: usize,
    rec: usize,
    row: usize,
    context: usize,
    base: usize,
    hidden: usize,
    vocab: usize,
) -> Result<Budget> {
    let requested = match setting.trim().to_ascii_lowercase().as_str() {
        "auto" => MAX,
        s => s
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=MAX).contains(n))
            .ok_or_else(|| error("expected 1..8 or auto"))?,
    };
    // Reserve full spill capacity even if all paths currently fit the tree.
    let sizes = || -> Option<(usize, usize)> {
        let rows = context.checked_sub(base / 4 * 4)?;
        let scratch = hidden
            .checked_add(vocab)?
            .checked_mul(WIDTH)?
            .checked_add(context)?
            .checked_mul(4)?;
        let shared = rec.checked_add(scratch)?.checked_add(4096)?;
        let private = rec
            .checked_add(row.checked_mul(rows)?)?
            .checked_add(context.checked_mul(4)?)?
            .checked_add(4096)?;
        Some((shared, private))
    };
    let (shared_bytes, per_slot_bytes) = sizes().ok_or_else(|| error("forest size overflow"))?;
    let slots = requested.min(available.saturating_sub(shared_bytes) / per_slot_bytes);
    if slots == 0 {
        return Err(error("insufficient forest headroom"));
    }
    Ok(Budget {
        slots,
        shared_bytes,
        per_slot_bytes,
    })
}

#[cfg(feature = "flash")]
pub struct Qwen4ForestBatch {
    engine: Qwen4Engine,
    budget: Budget,
    // Prefix KV stays in GraphCtx. Only the partial final pool (four
    // positions) can be overwritten when a branch completes that pool.
    base: usize,
    root: i32,
    checkpoint: Vec<u8>,
    history: Vec<i32>,
    lanes: Vec<Qwen4SlotState>,
    logits: Vec<f32>,
    hidden: Vec<f32>,
    poisoned: bool,
}

#[cfg(feature = "flash")]
impl Qwen4ForestBatch {
    /// Headroom covers additional forest state. Reserve model, graph workspace
    /// and caller-owned sampling resources separately. Use a plain CPU engine.
    pub fn new(mut engine: Qwen4Engine, prompt: &[u32], headroom: usize) -> Result<Self> {
        let (&root, anchor) = prompt.split_last().ok_or_else(|| error("empty prompt"))?;
        if anchor.is_empty()
            || prompt.len() >= engine.context
            || root as usize >= engine.n_vocab()
            || engine.ctx.kv_row_bytes() == 0
            || engine.ctx.is_kv_paged()
            || engine.sleeping
            || engine.mtp.is_some()
            || engine.dflash2.is_some()
            || engine.npu_active()
            || engine._gpu.is_some()
            || !cfg!(all(target_os = "linux", target_arch = "aarch64"))
        {
            return Err(error(
                "forest requires a plain resident Linux ARM CPU graph and a valid shared prompt",
            ));
        }
        let setting = std::env::var("OXE_QWEN4_MAX_SLOTS").unwrap_or_else(|_| "1".into());
        let budget = admission(
            &setting,
            headroom,
            engine.ctx.recurrent_bytes(),
            engine.ctx.kv_row_bytes(),
            engine.context,
            anchor.len(),
            engine.ctx.h_dim(),
            engine.n_vocab(),
        )?;
        engine.set_cancel(None);
        engine.set_decode_mode(FastMode::Strict);
        engine.reset();
        engine.prefill_quiet(anchor)?;
        let (base, checkpoint) = engine.ctx.save_recurrent();
        let mut history = Vec::with_capacity(engine.context);
        history.extend(anchor.iter().map(|&t| t as i32));
        // Also expose the initial distribution to callers with no private suffix.
        engine.decode(root)?;
        engine
            .ctx
            .restore_recurrent(base, &checkpoint)
            .map_err(EngineError)?;
        let logits = Vec::with_capacity(WIDTH * engine.n_vocab());
        let hidden = Vec::with_capacity(WIDTH * engine.ctx.h_dim());
        Ok(Self {
            engine,
            budget,
            base,
            checkpoint,
            history,
            root: root as i32,
            lanes: Vec::new(),
            logits,
            hidden,
            poisoned: false,
        })
    }
    pub fn budget(&self) -> &Budget {
        &self.budget
    }
    pub fn prompt_logits(&self) -> &[f32] {
        &self.engine.logits
    }

    /// Supply a fresh sampler already primed for the request's penalties.
    pub fn fork(&mut self, sampler: Sampler) -> Result<Slot> {
        // The lane owns exactly one handle. Dropping the last external
        // handle is equivalent to explicit cancellation at admission.
        self.lanes.retain(Qwen4SlotState::in_use);
        if self.poisoned || self.lanes.len() >= self.budget.slots {
            return Err(error("forest unavailable or full"));
        }
        let id = Slot(Arc::new(AtomicBool::new(false)));
        self.lanes.push(Qwen4SlotState {
            id: id.clone(),
            path: Vec::new(),
            delta: None,
            sampler,
        });
        Ok(id)
    }
    pub fn sampler(&mut self, id: &Slot) -> Option<&mut Sampler> {
        self.lanes
            .iter_mut()
            .find(|s| id.live() && Arc::ptr_eq(&id.0, &s.id.0))
            .map(|s| &mut s.sampler)
    }

    /// One input per participating slot. Idle slots keep their cursor. Returns
    /// rows in input order, suppressing cancellations observed after dispatch.
    /// A graph error invalidates the batch, never resume a partial commit.
    pub fn step(&mut self, inputs: &[(Slot, u32)]) -> Result<Vec<Option<&[f32]>>> {
        if self.poisoned || inputs.len() > MAX {
            return Err(error("invalid forest step"));
        }
        let mut plan = Vec::new();
        for (out, (id, t)) in inputs.iter().enumerate() {
            if !id.live() {
                continue;
            }
            let i = self
                .lanes
                .iter()
                .position(|s| Arc::ptr_eq(&s.id.0, &id.0))
                .ok_or_else(|| error("foreign slot"))?;
            if plan.iter().any(|&(_, j, _)| j == i)
                || *t as usize >= self.engine.n_vocab()
                || self.lanes[i].path.len() >= self.engine.context - self.base - 1
            {
                return Err(error("duplicate lane, invalid token or full context"));
            }
            plan.push((out, i, *t as i32));
        }
        let mut rows = vec![None; inputs.len()];
        if plan.is_empty() {
            return Ok(rows);
        }
        let mut tree = Tree::default();
        let cap = self
            .engine
            .verify_cap()
            .min(self.engine.context - self.base);
        let joint = plan.iter().all(|&(out, i, t)| {
            let lane = &self.lanes[i];
            lane.delta.is_none()
                && tree.insert(
                    out,
                    std::iter::once(self.root)
                        .chain(lane.path.iter().copied())
                        .chain([t]),
                    cap,
                )
        });
        self.poisoned = true;
        let v = self.engine.n_vocab();
        let _pause = self.engine._experts.as_ref().map(|e| e.pause_prewarm());
        let ctx = &mut self.engine.ctx;
        if joint {
            let n = tree.tokens.len();
            self.logits.resize(n * v, 0.);
            self.hidden.resize(n * ctx.h_dim(), 0.);
            if ctx.pos() != self.base {
                ctx.restore_recurrent(self.base, &self.checkpoint)
                    .map_err(EngineError)?;
            }
            ctx.arm_verify(&[], false);
            ctx.verify_tree(
                &tree.tokens,
                &tree.parents,
                qwen4exp::graph::active_threads(n, self.engine.threads, self.engine.threads_verify),
                &mut self.logits,
                &mut self.hidden,
            )
            .map_err(EngineError)?;
            // Each path is its own replay journal. Discard native pending
            // state before another slot can use the shared graph.
            ctx.restore_recurrent(self.base, &self.checkpoint)
                .map_err(EngineError)?;
        } else {
            self.logits.resize(inputs.len() * v, 0.);
            for &(out, i, t) in &plan {
                let lane = &mut self.lanes[i];
                let start = self.base / 4 * 4;
                self.history.truncate(self.base);
                self.history.push(self.root);
                self.history.extend_from_slice(&lane.path);
                if let Some(d) = &lane.delta {
                    let mut src = d.kv.as_slice();
                    for (lo, hi) in pages(start, self.history.len()) {
                        ctx.kv_rows_load(lo, hi, &mut src)
                            .map_err(|e| EngineError(e.to_string()))?;
                    }
                    ctx.restore_segmented_snapshot(&self.history, &d.recurrent)
                        .map_err(EngineError)?;
                } else {
                    ctx.restore_recurrent(self.base, &self.checkpoint)
                        .map_err(EngineError)?;
                    for tok in &self.history[self.base..] {
                        ctx.decode_quiet(std::slice::from_ref(tok), self.engine.threads)
                            .map_err(EngineError)?;
                    }
                }
                ctx.decode(
                    &[t],
                    self.engine.threads,
                    &mut self.logits[out * v..(out + 1) * v],
                    None,
                )
                .map_err(EngineError)?;
                let d = lane.delta.get_or_insert_with(|| Delta {
                    recurrent: Vec::new(),
                    kv: Vec::with_capacity((self.engine.context - start) * ctx.kv_row_bytes()),
                });
                let end = ctx.save_recurrent_into(&mut d.recurrent);
                let complete = (d.kv.len() / ctx.kv_row_bytes()) / PAGE * PAGE;
                d.kv.truncate(complete * ctx.kv_row_bytes());
                for (lo, hi) in pages(start + complete, end) {
                    ctx.kv_rows_save(lo, hi, &mut d.kv)
                        .map_err(|e| EngineError(e.to_string()))?;
                }
            }
        }
        for (out, i, t) in plan {
            let lane = &mut self.lanes[i];
            if lane.id.live() {
                if lane.path.is_empty() {
                    lane.path.reserve_exact(self.engine.context - self.base);
                }
                lane.path.push(t);
                let r = if joint { tree.leaves[out] } else { out };
                rows[out] = Some(&self.logits[r * v..(r + 1) * v]);
            }
        }
        self.poisoned = false;
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "flash")]
    use crate::sampling::argmax;
    use crate::sampling::SamplingParams;
    #[cfg(feature = "flash")]
    use std::time::Instant;

    #[test]
    fn delta_pages_keep_complete_pools() {
        for base in 2048..2052 {
            let start = base / 4 * 4;
            for end in base + 1..base + 3 * PAGE {
                let mut cursor = start;
                for (a, b) in pages(start, end) {
                    assert_eq!(a, cursor);
                    assert_eq!(a % 4, 0);
                    assert!((1..=PAGE).contains(&(b - a)));
                    cursor = b;
                }
                assert_eq!(cursor, end);
            }
        }
    }

    #[test]
    fn bounded_admission() {
        let fit = |s: &str, n| admission(s, n, 63 << 20, 16384, 4096, 2049, 2048, 250000);
        let all = fit("auto", usize::MAX).unwrap();
        assert_eq!(all.slots, 8);
        let four = all.shared_bytes + 4 * all.per_slot_bytes;
        assert_eq!(fit("auto", four).unwrap().slots, 4);
        assert_eq!(fit("8", four - 1).unwrap().slots, 3);
        assert_eq!(fit("1", four).unwrap().slots, 1);
        for s in ["0", "9", "bad"] {
            assert!(fit(s, four).is_err())
        }
        assert!(fit("2", all.shared_bytes).is_err());
        assert!(admission("auto", usize::MAX, 1, usize::MAX, 8, 4, 1, 1).is_err());
    }

    #[test]
    fn radix_paths_preserve_ancestry() {
        for b in 1..=MAX {
            let mut tree = Tree::default();
            for i in 0..b {
                assert!(tree.insert(i, [1, 2, i as i32, 7].into_iter(), WIDTH));
            }
            assert_eq!(tree.tokens.len(), 2 + 2 * b);
            for i in 0..b {
                let mut at = tree.leaves[i] as i32;
                for token in [7, i as i32, 2, 1] {
                    assert_eq!(tree.tokens[at as usize], token);
                    at = tree.parents[at as usize];
                }
                assert_eq!(at, -1);
            }
            assert!(!tree.insert(0, [9].into_iter(), WIDTH));
        }
        let mut tree = Tree::default();
        assert!(tree.insert(0, 0..WIDTH as i32, WIDTH));
        assert!(!tree.insert(1, [0, 99].into_iter(), WIDTH));
        assert_eq!(tree.tokens.len(), WIDTH);
    }

    // A deterministic recurrent fixture for hosts that cannot link the ARM
    // graph. Attention depends on the full history, including its order.
    #[derive(Clone, Default)]
    struct Fixture {
        bank: [f32; 8],
        kv: Vec<f32>,
    }
    impl Fixture {
        fn push(&mut self, token: i32) -> [u32; 8] {
            let x = (token as f32 + self.kv.len() as f32) * 0.001;
            self.kv.push(x);
            let attention = self.kv.iter().rev().fold(0f32, |a, k| a * 0.875 + k);
            for (j, value) in self.bank.iter_mut().enumerate() {
                *value = *value * 0.75 + (attention + x) / (j + 1) as f32;
            }
            self.bank.map(f32::to_bits)
        }
    }

    #[test]
    fn synthetic_replay_matches_independent_prefills() {
        let mut anchor = Fixture::default();
        for t in 1..=256 {
            anchor.push(t);
        }
        for b in [1, 2, 4, 8] {
            let mut packed = Tree::default();
            let mut expected = Vec::new();
            for i in 0..b {
                let mut independent = Fixture::default();
                for t in 1..=256 {
                    independent.push(t);
                }
                let path = [257, 10 + i as i32, 99];
                assert!(packed.insert(i, path.into_iter(), WIDTH));
                let mut row = [0; 8];
                for t in path {
                    row = independent.push(t);
                }
                expected.push(row);
            }
            let mut states: Vec<Fixture> = Vec::new();
            let mut rows = Vec::new();
            for (&p, &t) in packed.parents.iter().zip(&packed.tokens) {
                let mut state = if p < 0 { &anchor } else { &states[p as usize] }.clone();
                rows.push(state.push(t));
                states.push(state);
            }
            for (i, row) in expected.iter().enumerate() {
                assert_eq!(rows[packed.leaves[i]], *row);
            }
        }
    }

    fn greedy() -> Sampler {
        Sampler::new(SamplingParams {
            temperature: 0.,
            ..Default::default()
        })
    }

    #[test]
    fn cancelled_and_abandoned_handles_recycle() {
        let lane = || Qwen4SlotState {
            id: Slot(Arc::new(AtomicBool::new(false))),
            sampler: greedy(),
            #[cfg(feature = "flash")]
            path: Vec::new(),
            #[cfg(feature = "flash")]
            delta: None,
        };
        let mut lanes: Vec<_> = (0..4).map(|_| lane()).collect();
        let mut handles: Vec<_> = lanes.iter().map(|s| s.id.clone()).collect();
        let stale = handles[1].clone();
        std::thread::scope(|scope| {
            scope.spawn(|| stale.cancel());
        });
        lanes.retain(Qwen4SlotState::in_use);
        assert_eq!(lanes.len(), 3);
        lanes.insert(1, lane());
        handles[1] = lanes[1].id.clone();
        stale.cancel();
        for (h, s) in handles.iter().zip(&lanes) {
            assert!(s.in_use() && Arc::ptr_eq(&h.0, &s.id.0));
        }
        assert_eq!(lanes[1].sampler.sample(&[0.0, 1.0]), 1);
        handles.clear();
        assert!(lanes.iter().all(|s| !s.in_use()));
    }

    #[cfg(feature = "flash")]
    #[test]
    #[ignore = "Linux ARM, OXE_MODEL_QWEN4 and OXE_QWEN4_MAX_SLOTS=8"]
    fn live_parity_and_throughput() {
        let path = std::env::var("OXE_MODEL_QWEN4").unwrap();
        let open = || Qwen4Engine::open(std::path::Path::new(&path), 4096, 8, 8).unwrap();
        let prompt: Vec<u32> = (1..=2051).collect();
        let fingerprint = |row: &[f32]| {
            assert!(row.iter().all(|x| x.is_finite()));
            (
                argmax(row),
                crate::prefix_store::sha256_hex(
                    &row.iter()
                        .flat_map(|x| x.to_bits().to_le_bytes())
                        .collect::<Vec<_>>(),
                ),
            )
        };
        let mut engine = open();
        let mut refs = Vec::new();
        for agent in 0..5 {
            engine.reset();
            engine.set_decode_mode(FastMode::Strict);
            engine.prefill_quiet(&prompt[..prompt.len() - 1]).unwrap();
            let mut expected = vec![fingerprint(engine.decode(*prompt.last().unwrap()).unwrap())];
            let mut token = 100 + agent;
            for _ in 0..16 {
                let row = fingerprint(engine.decode(token).unwrap());
                token = row.0;
                expected.push(row);
            }
            refs.push(expected);
        }
        drop(engine);
        for b in [1, 2, 4] {
            let mut batch = Qwen4ForestBatch::new(open(), &prompt, 2 << 30).unwrap();
            let mut inputs: Vec<_> = (0..b)
                .map(|i| (batch.fork(greedy()).unwrap(), 100 + i as u32))
                .collect();
            let mut agents: Vec<_> = (0..b).collect();
            let mut cursors = vec![0; b];
            for &agent in &agents {
                assert_eq!(fingerprint(batch.prompt_logits()), refs[agent][0])
            }
            let mut joint = std::time::Duration::ZERO;
            let mut serial = joint;
            let mut packed = 0;
            for round in 0..16 {
                if b == 4 && round == 2 {
                    let stale = inputs[1].0.clone();
                    stale.cancel();
                    inputs[1] = (batch.fork(greedy()).unwrap(), 104);
                    stale.cancel();
                    agents[1] = 4;
                    cursors[1] = 0;
                    assert!(batch.step(&[(stale, 1)]).unwrap()[0].is_none());
                }
                let now = Instant::now();
                let rows = batch.step(&inputs).unwrap();
                let elapsed = now.elapsed();
                for (i, row) in rows.into_iter().enumerate() {
                    cursors[i] += 1;
                    let got = fingerprint(row.unwrap());
                    assert_eq!(
                        got, refs[agents[i]][cursors[i]],
                        "B={b} lane={i} round={round}"
                    );
                    inputs[i].1 = got.0;
                }
                if batch.lanes.iter().any(|s| s.delta.is_some()) {
                    serial += elapsed
                } else {
                    joint += elapsed;
                    packed += 1;
                }
            }
            assert!(packed > 0);
            let saved = (b - 1) * (batch.base / 4 * 4 * batch.engine.ctx.kv_row_bytes());
            eprintln!("B={b} packed_steps={packed} joint_tok_s={:.2} total_tok_s={:.2} avoided_prefix_kv_bytes={saved}",(packed*b) as f64/joint.as_secs_f64(),(16*b) as f64/(joint+serial).as_secs_f64());
        }
    }
}
