//! Cooperative multi-root execution on one strict CPU graph.
use super::{error, pages, Result, Slot, PAGE};
use std::sync::{atomic::AtomicBool, Arc, Weak};

pub type SlotId = Slot;
pub const DECODE_STEPS_BETWEEN_CHUNKS: usize = 2;
pub const PREFILL_CHUNK: usize = 64;
const LIMIT: usize = 4;

// The graph owns the backing slabs for these immutable ranges. A partial
// indexer pool becomes private when its fourth position is written.
struct Prefix {
    resident: Vec<(usize, usize)>,
    recurrent: Vec<u8>,
    tokens: Vec<i32>,
}
impl Prefix {
    fn start(&self) -> usize {
        self.resident.last().map_or(0, |p| p.1)
    }
}
// Private to one live slot. The root owns all KV pages through this
// suffix. On a branch, discard the incomplete page before the next save.
struct Turn {
    suffix: Vec<u32>,
    recurrent: Vec<u8>,
    logits: Vec<f32>,
}
impl crate::hot_session::Point for Turn {
    fn prefix(&self) -> &[u32] {
        &self.suffix
    }
    fn bytes(&self) -> usize {
        self.recurrent.capacity() + 4 * (self.logits.capacity() + self.suffix.capacity())
    }
}
struct Root {
    hot: crate::hot_session::HotSessionPool<Turn>,
    id: SlotId,
    prefix: Arc<Prefix>,
    recurrent: Vec<u8>,
    table: Vec<Vec<u8>>,
    tail: Vec<i32>,
    committed: usize,
    steps: usize,
    logits: Vec<f32>,
}
impl Root {
    fn ready(&self) -> bool {
        self.committed == self.tail.len()
    }
    fn pos(&self) -> usize {
        self.prefix.tokens.len() + self.committed
    }
    fn matches(&self, id: &SlotId) -> bool {
        Arc::ptr_eq(&self.id.0, &id.0)
    }
    // Only the last, partially filled page can change on append.
    fn save_pages(
        &mut self,
        context: usize,
        row: usize,
        mut save: impl FnMut(usize, usize, &mut Vec<u8>) -> Result<()>,
    ) -> Result<()> {
        let start = self.prefix.start();
        let complete = self.table.last().map_or(0, |last| {
            self.table.len() - usize::from(last.len() / row < PAGE)
        });
        for (i, (a, b)) in pages(start + complete * PAGE, self.pos()).enumerate() {
            let idx = complete + i;
            if idx == self.table.len() {
                self.table
                    .push(Vec::with_capacity((context - a).min(PAGE) * row));
            }
            let page = &mut self.table[idx];
            page.clear();
            save(a, b, page)?;
            if page.len() != (b - a) * row {
                return Err(error("Qwen4 KV page size mismatch"));
            }
        }
        Ok(())
    }
}
trait Graph {
    fn recurrent_bytes(&self) -> usize;
    fn capture(&self) -> Vec<u8>;
    fn rewind(&mut self, pos: usize, recurrent: &[u8]) -> Result<()>;
    fn save(&mut self, r: &mut Root) -> Result<()>;
    fn load(&mut self, r: &Root) -> Result<()>;
    fn run(&mut self, tokens: &[i32], logits: &mut [f32]) -> Result<()>;
}
struct Coordinator<G> {
    graph: G,
    prefix: Arc<Prefix>,
    roots: Vec<Root>,
    current: Weak<AtomicBool>,
    context: usize,
    vocab: usize,
    hot_per_slot: usize,
    limit: usize,
    poisoned: bool,
}
impl<G: Graph> Coordinator<G> {
    fn reap(&mut self) {
        self.roots
            .retain(|r| r.id.live() && Arc::strong_count(&r.id.0) > 1);
    }
    fn join(&mut self, suffix: &[u32]) -> Result<SlotId> {
        self.reap();
        let room = self.context - self.prefix.tokens.len();
        if self.poisoned
            || self.roots.len() >= self.limit
            || suffix.len() > room
            || (self.prefix.tokens.is_empty() && suffix.is_empty())
            || suffix.iter().any(|&t| t as usize >= self.vocab)
        {
            return Err(error("invalid prompt or unavailable Qwen4 slot"));
        }
        let id = Slot(Arc::new(AtomicBool::new(false)));
        let mut tail = Vec::with_capacity(room);
        tail.extend(suffix.iter().map(|&t| t as i32));
        self.roots.push(Root {
            hot: crate::hot_session::HotSessionPool::new(self.hot_per_slot),
            id: id.clone(),
            prefix: self.prefix.clone(),
            recurrent: Vec::new(),
            table: Vec::with_capacity((self.context - self.prefix.start()).div_ceil(PAGE)),
            tail,
            committed: 0,
            steps: 0,
            logits: vec![0.; self.vocab],
        });
        Ok(id)
    }

    fn pin(&mut self, i: usize) {
        let r = &mut self.roots[i];
        if !r.hot.enabled() {
            return;
        }
        let bytes = self
            .graph
            .recurrent_bytes()
            .saturating_add(r.committed.saturating_add(r.logits.len()).saturating_mul(4));
        if r.hot.prepare(r.committed, bytes) {
            r.hot.put(Turn {
                suffix: r.tail[..r.committed].iter().map(|&t| t as u32).collect(),
                recurrent: self.graph.capture(),
                logits: r.logits.clone(),
            });
        }
    }

    fn rewind(&mut self, id: &SlotId, suffix: &[u32]) -> Result<bool> {
        if self.poisoned || !id.live() {
            return Err(error("invalid Qwen4 rewind"));
        }
        let i = self
            .roots
            .iter()
            .position(|r| r.matches(id))
            .ok_or_else(|| error("foreign slot"))?;
        let r = &self.roots[i];
        if suffix.is_empty() || !r.ready() || r.hot.nearest(suffix) != suffix.len() {
            return Ok(false);
        }
        self.poisoned = true;
        self.activate(i)?;
        let r = &mut self.roots[i];
        let point = r
            .hot
            .take(suffix)
            .ok_or_else(|| error("changed Qwen4 checkpoint"))?;
        r.committed = suffix.len();
        r.tail.truncate(r.committed);
        self.graph.rewind(r.pos(), &point.recurrent)?;
        r.table.truncate((r.pos() - r.prefix.start()) / PAGE);
        r.logits.copy_from_slice(&point.logits);
        r.hot.put(point);
        r.steps = 0;
        self.poisoned = false;
        Ok(true)
    }

    // Save only on a root change. A lone decoder stays resident.
    fn activate(&mut self, i: usize) -> Result<()> {
        if self.current.as_ptr() != Arc::as_ptr(&self.roots[i].id.0) {
            if let Some(prev) = self
                .roots
                .iter_mut()
                .find(|r| r.id.live() && self.current.as_ptr() == Arc::as_ptr(&r.id.0))
            {
                self.graph.save(prev)?;
            }
            self.graph.load(&self.roots[i])?;
            self.current = Arc::downgrade(&self.roots[i].id.0);
        }
        Ok(())
    }

    fn dispatch(&mut self, i: usize, t: Option<u32>) -> Result<()> {
        self.poisoned = true;
        self.activate(i)?;
        let r = &mut self.roots[i];
        if let Some(t) = t {
            r.tail.push(t as i32);
        }
        let end = (r.committed + PREFILL_CHUNK).min(r.tail.len());
        self.graph.run(&r.tail[r.committed..end], &mut r.logits)?;
        if r.id.live() {
            r.committed = end;
            if t.is_none() && r.ready() {
                self.pin(i);
            }
        }
        self.poisoned = false;
        Ok(())
    }

    fn tick(&mut self, inputs: &[(SlotId, u32)]) -> Result<Option<SlotId>> {
        if self.poisoned || inputs.len() > self.limit {
            return Err(error("invalid Qwen4 round"));
        }
        self.reap();
        use oxe_core::verify_forest::{DraftSource, VerifyForest, VerifyRow};
        let generations: [u64; LIMIT] =
            std::array::from_fn(|i| self.roots.get(i).map_or(0, |r| r.pos() as u64));
        let mut forest =
            VerifyForest::new(&generations).ok_or_else(|| error("invalid slot count"))?;
        let mut plan = [None; LIMIT];
        for (id, t) in inputs {
            if !id.live() {
                continue;
            }
            let i = self
                .roots
                .iter()
                .position(|r| r.matches(id))
                .ok_or_else(|| error("foreign slot"))?;
            let r = &self.roots[i];
            if !r.ready()
                || r.pos() >= self.context
                || *t as usize >= self.vocab
                || plan[i].is_some()
            {
                return Err(error("invalid decode input"));
            }
            plan[i] = Some(
                forest
                    .push(VerifyRow {
                        slot_id: i,
                        slot_generation: generations[i],
                        token_id: *t,
                        depth: 0,
                        parent_row: None,
                        state_destination: 0,
                        proposal_prob: 1.,
                        source: DraftSource::Series,
                    })
                    .ok_or_else(|| error("invalid decode row"))?,
            );
        }
        // Start with the resident decoder to avoid a round-boundary
        // snapshot. Idle roots retain their own cursor and decode credit.
        let first = self
            .roots
            .iter()
            .position(|r| self.current.as_ptr() == Arc::as_ptr(&r.id.0))
            .unwrap_or(0);
        for i in (first..self.roots.len()).chain(0..first) {
            if let Some(row) = plan[i] {
                let token = forest
                    .resolve(row, i, self.roots[i].pos() as u64)
                    .ok_or_else(|| error("stale decode row"))?
                    .token_id;
                if self.roots[i].id.live() {
                    self.dispatch(i, Some(token))?;
                    let r = &mut self.roots[i];
                    r.steps = (r.steps + 1).min(DECODE_STEPS_BETWEEN_CHUNKS);
                }
            }
        }
        if self
            .roots
            .iter()
            .any(|r| r.id.live() && r.ready() && r.steps < DECODE_STEPS_BETWEEN_CHUNKS)
        {
            return Ok(None);
        }
        if let Some(i) = self.roots.iter().position(|r| !r.ready() && r.id.live()) {
            self.dispatch(i, None)?;
            for r in &mut self.roots {
                r.steps = 0;
            }
            let id = &self.roots[i].id;
            return Ok(id.live().then(|| id.clone()));
        }
        Ok(None)
    }
}

// Reserve even untouched graph KV, one prefix checkpoint and history scratch.
// Private pages include the incomplete four-position indexer pool.
fn charge(
    context: usize,
    base: usize,
    row: usize,
    rec: usize,
    vocab: usize,
    slots: usize,
) -> Option<usize> {
    let start = base / 4 * 4;
    let private = context.checked_sub(start)?;
    let table = private
        .div_ceil(PAGE)
        .checked_mul(std::mem::size_of::<Vec<u8>>() + 64)?;
    let lane = rec
        .checked_add(private.checked_mul(row)?)?
        .checked_add(table)?
        .checked_add(private.checked_add(vocab)?.checked_mul(4)?)?
        .checked_add(4096)?;
    context
        .checked_mul(row)?
        .checked_add(rec)?
        .checked_add(
            context
                .checked_add(base)?
                .checked_add(vocab)?
                .checked_mul(4)?,
        )?
        .checked_add(start.div_ceil(PAGE).checked_mul(32)?)?
        .checked_add(lane.checked_mul(slots)?)?
        .checked_add(4096)
}

#[cfg(feature = "flash")]
mod native {
    use super::super::{Engine, FastMode, Qwen4Engine};
    use super::*;
    use crate::{cow_pool, engine::EngineError};

    struct Cpu {
        engine: Qwen4Engine,
        history: Vec<i32>,
    }

    impl Graph for Cpu {
        fn recurrent_bytes(&self) -> usize {
            self.engine.ctx.recurrent_bytes()
        }
        fn capture(&self) -> Vec<u8> {
            self.engine.ctx.save_recurrent().1
        }
        fn rewind(&mut self, pos: usize, recurrent: &[u8]) -> Result<()> {
            self.engine
                .ctx
                .restore_recurrent(pos, recurrent)
                .map_err(EngineError)
        }
        fn save(&mut self, r: &mut Root) -> Result<()> {
            let ctx = &self.engine.ctx;
            if ctx.save_recurrent_into(&mut r.recurrent) != r.pos() {
                return Err(error("Qwen4 cursor mismatch"));
            }
            r.save_pages(self.engine.context, ctx.kv_row_bytes(), |a, b, page| {
                ctx.kv_rows_save(a, b, page)
                    .map_err(|e| EngineError(e.to_string()))
            })
        }
        fn load(&mut self, r: &Root) -> Result<()> {
            let ctx = &mut self.engine.ctx;
            self.history.truncate(r.prefix.tokens.len());
            self.history.extend_from_slice(&r.tail[..r.committed]);
            if r.committed != 0 && r.table.len() != (r.pos() - r.prefix.start()).div_ceil(PAGE) {
                return Err(error("incomplete Qwen4 page table"));
            }
            for ((a, b), page) in pages(r.prefix.start(), r.pos()).zip(&r.table) {
                ctx.kv_rows_load(a, b, &mut page.as_slice())
                    .map_err(|e| EngineError(e.to_string()))?;
            }
            let rec = if r.committed == 0 {
                &r.prefix.recurrent
            } else {
                &r.recurrent
            };
            ctx.restore_segmented_snapshot(&self.history, rec)
                .map_err(EngineError)
        }
        fn run(&mut self, tokens: &[i32], logits: &mut [f32]) -> Result<()> {
            let e = &mut self.engine;
            let _pause = e._experts.as_ref().map(|x| x.pause_prewarm());
            let threads = qwen4exp::graph::active_threads(tokens.len(), e.threads, e.threads_batch);
            e.ctx
                .decode(tokens, threads, logits, None)
                .map_err(EngineError)
        }
    }

    /// One trusted prefix and up to four independently advancing CPU roots.
    pub struct Qwen4MultiRoot(Coordinator<Cpu>);
    impl Qwen4MultiRoot {
        /// Caller headroom must exclude weights, graph workspace and external samplers.
        pub fn new(
            mut engine: Qwen4Engine,
            prompt: &[u32],
            slots: usize,
            headroom: usize,
        ) -> Result<Self> {
            let context = engine.context;
            let vocab = engine.n_vocab();
            let row = engine.ctx.kv_row_bytes();
            if !(2..=LIMIT).contains(&slots)
                || prompt.len() >= context
                || row == 0
                || prompt.iter().any(|&t| t as usize >= vocab)
                || engine.ctx.is_kv_paged()
                || engine.sleeping
                || engine.mtp.is_some()
                || engine.dflash2.is_some()
                || engine.npu_active()
                || engine._gpu.is_some()
                || !cfg!(all(target_os = "linux", target_arch = "aarch64"))
            {
                return Err(error(
                    "multi-root requires a plain resident Linux ARM CPU graph",
                ));
            }
            let bytes = charge(
                context,
                prompt.len(),
                row,
                engine.ctx.recurrent_bytes(),
                vocab,
                slots,
            )
            .ok_or_else(|| error("Qwen4 slot budget overflow"))?;
            cow_pool::require(
                cow_pool::headroom().map(|n| n.min(headroom)),
                &[cow_pool::reserve(context), bytes],
            )
            .map_err(EngineError)?;
            engine.set_cancel(None);
            engine.set_decode_mode(FastMode::Strict);
            engine.reset();
            if !prompt.is_empty() {
                engine.prefill(prompt)?;
            }
            let (_, recurrent) = engine.ctx.save_recurrent();
            let mut history = Vec::with_capacity(context);
            history.extend(prompt.iter().map(|&t| t as i32));
            let prefix = Arc::new(Prefix {
                resident: pages(0, prompt.len() / 4 * 4).collect(),
                tokens: history.clone(),
                recurrent,
            });
            Ok(Self(Coordinator {
                graph: Cpu { engine, history },
                prefix,
                roots: Vec::with_capacity(slots),
                current: Default::default(),
                context,
                vocab,
                hot_per_slot: crate::hot_session::HotSessionPool::<Turn>::configured_bytes()
                    / slots,
                limit: slots,

                poisoned: false,
            }))
        }
        pub fn join(&mut self, suffix: &[u32]) -> Result<SlotId> {
            self.0.join(suffix)
        }
        /// Omitted ready lanes stay idle and hold up prefill until they have
        /// decoded twice or retired. Returns the lane receiving
        /// one chunk, if any. Read newly committed rows with logits.
        pub fn tick(&mut self, inputs: &[(SlotId, u32)]) -> Result<Option<SlotId>> {
            self.0.tick(inputs)
        }
        /// Restore a completed prompt suffix on the same slot. A cancelled
        /// ID stays retired. A miss leaves the live cursor untouched.
        pub fn rewind(&mut self, id: &SlotId, suffix: &[u32]) -> Result<bool> {
            self.0.rewind(id, suffix)
        }
        /// Absolute committed position, including the shared prompt.
        pub fn position(&self, id: &SlotId) -> Option<usize> {
            if self.0.poisoned || !id.live() {
                return None;
            }
            self.0.roots.iter().find(|r| r.matches(id)).map(Root::pos)
        }

        /// No row is visible while the suffix is incomplete or after cancellation.
        pub fn logits(&self, id: &SlotId) -> Option<&[f32]> {
            let r = self.0.roots.iter().find(|r| r.matches(id))?;
            if self.0.poisoned || !id.live() || !r.ready() {
                return None;
            }
            Some(if r.committed == 0 {
                &self.0.graph.engine.logits
            } else {
                &r.logits
            })
        }
        pub fn greedy(&self, id: &SlotId, reserved: &[u32]) -> Option<u32> {
            crate::sampling::argmax_excluding(self.logits(id)?, reserved)
        }
    }
}
#[cfg(feature = "flash")]
pub use native::Qwen4MultiRoot;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cow_pool, sampling::argmax_excluding};

    #[derive(Default)]
    struct Fixture {
        state: u8,
        kv: Vec<u8>,
        calls: Vec<usize>,
        saves: usize,
    }
    fn transition(state: u8, t: i32) -> u8 {
        state.wrapping_mul(31).wrapping_add(t as u8)
    }
    impl Graph for Fixture {
        fn recurrent_bytes(&self) -> usize {
            1
        }
        fn capture(&self) -> Vec<u8> {
            vec![self.state]
        }
        fn rewind(&mut self, pos: usize, recurrent: &[u8]) -> Result<()> {
            self.kv.truncate(pos);
            self.state = recurrent[0];
            Ok(())
        }
        fn save(&mut self, r: &mut Root) -> Result<()> {
            self.saves += 1;
            r.recurrent = vec![self.state];
            assert_eq!(r.pos(), self.kv.len());
            r.save_pages(512, 1, |a, b, page| {
                assert!(a >= 128);
                page.extend_from_slice(&self.kv[a..b]);
                Ok(())
            })
        }
        fn load(&mut self, r: &Root) -> Result<()> {
            self.state = r
                .recurrent
                .first()
                .copied()
                .unwrap_or(r.prefix.recurrent[0]);
            self.kv.resize(r.prefix.tokens.len(), 17);
            if r.committed > 0 {
                self.kv.truncate(r.prefix.start());
                self.kv.extend(r.table.iter().flatten().copied());
                assert_eq!(self.kv.len(), r.pos());
                let mut expected = 17;
                for (i, &t) in r.tail[..r.committed].iter().enumerate() {
                    expected = transition(expected, t);
                    assert_eq!(self.kv[r.prefix.tokens.len() + i], expected);
                }
                assert_eq!(expected, self.state);
            }
            Ok(())
        }
        fn run(&mut self, tokens: &[i32], logits: &mut [f32]) -> Result<()> {
            self.calls.push(tokens.len());
            for &t in tokens {
                self.state = transition(self.state, t);
                self.kv.push(self.state);
            }
            logits[0] = self.state as f32;
            Ok(())
        }
    }
    fn batch() -> Coordinator<Fixture> {
        Coordinator {
            graph: Fixture::default(),
            prefix: Arc::new(Prefix {
                resident: pages(0, 128).collect(),
                tokens: vec![1; 131],
                recurrent: vec![17],
            }),
            roots: Vec::new(),
            current: Weak::new(),
            context: 512,
            vocab: 256,
            hot_per_slot: 0,
            limit: LIMIT,
            poisoned: false,
        }
    }

    #[test]
    fn hot_rewind_slot() {
        let mut c = batch();
        c.hot_per_slot = 1 << 20;
        let suffix = [3; 70];
        let id = c.join(&suffix).unwrap();
        c.tick(&[]).unwrap();
        c.tick(&[]).unwrap();
        let expected = c.roots[0].logits.clone();
        let kv = c.graph.kv.clone();
        let old = c.graph.state;
        let peer = c.join(&[]).unwrap();
        let mut times = vec![];
        for _ in 0..17 {
            c.tick(&[(peer.clone(), 4)]).unwrap();
            c.tick(&[(id.clone(), 9)]).unwrap();
            let peer_logits = c.roots[1].logits.clone();
            assert!(!c.rewind(&id, &[8; 70]).unwrap());
            let ptr = c.graph.kv.as_ptr();
            let start = std::time::Instant::now();
            assert!(c.rewind(&id, &suffix).unwrap());
            times.push(start.elapsed());
            assert_eq!(ptr, c.graph.kv.as_ptr());
            assert_eq!(c.graph.kv, kv);
            assert_eq!(c.graph.state, old);
            assert_eq!(c.roots[0].logits, expected);
            assert_eq!(c.roots[1].logits, peer_logits);
        }
        times.sort();
        eprintln!(
            "Qwen4 slot fixture median={:?} max={:?}",
            times[8], times[16]
        );
        assert!(times[8] < std::time::Duration::from_millis(1));
        id.cancel();
        assert!(c.rewind(&id, &suffix).is_err());
    }

    #[test]
    fn divergent_roots_commit_once_across_page_boundaries() {
        for width in 2..=4 {
            let mut c = batch();
            let mut inputs: Vec<_> = (0..width)
                .map(|i| (c.join(&[]).unwrap(), i as u32 + 1))
                .collect();
            let mut states = [17; 4];
            for round in 0..140 {
                if round == 33 {
                    inputs[0].0.cancel();
                    inputs.remove(0);
                    inputs.push((c.join(&[]).unwrap(), 9));
                    states[..width].rotate_left(1);
                    states[width - 1] = 17;
                }
                c.tick(&inputs).unwrap();
                for (i, (_, t)) in inputs.iter().enumerate() {
                    states[i] = transition(states[i], *t as i32);
                    assert_eq!(c.roots[i].logits[0], states[i] as f32);
                }
            }
            assert_eq!(c.graph.calls, vec![1; 140 * width]);
            assert_eq!(c.roots[0].committed, 140);
            assert_eq!(c.roots[width - 1].committed, 107);
        }
    }

    #[test]
    fn decode_priority_and_no_credit_for_invalid_rounds() {
        let mut c = batch();
        let a = c.join(&[]).unwrap();
        let b = c.join(&[3; 129]).unwrap();
        let d = c.join(&[4; 70]).unwrap();
        assert!(c.tick(&[]).unwrap().is_none());
        assert!(c.tick(&[(a.clone(), 1), (a.clone(), 1)]).is_err());
        assert!(c.graph.calls.is_empty());
        for i in 1..=6 {
            let chunk = c.tick(&[(a.clone(), 1)]).unwrap();
            assert_eq!(chunk.is_some(), i % 2 == 0);
        }
        assert_eq!(c.graph.calls, [1, 1, 64, 1, 1, 64, 1, 1, 1]);
        assert!(c.tick(&[(a.clone(), 1)]).unwrap().is_none());
        assert_eq!(c.roots[1].committed, 129);
        for _ in 0..2 {
            c.tick(&[(a.clone(), 1), (b.clone(), 2)]).unwrap();
        }
        assert_eq!(&c.graph.calls[10..], &[1, 1, 1, 1, 64]);
        assert!(c.roots[2].matches(&d));
        assert_eq!(c.roots[2].committed, 64);
    }

    #[test]
    fn prefix_release_and_lone_decoder_stays_resident() {
        let mut c = batch();
        let weak = Arc::downgrade(&c.prefix);
        let a = c.join(&[]).unwrap();
        let b = c.join(&[]).unwrap();
        assert_eq!(weak.strong_count(), 3);
        assert_eq!(c.prefix.start(), 128);
        drop(b);
        for _ in 0..32 {
            c.tick(&[(a.clone(), 5)]).unwrap();
        }
        assert_eq!(c.graph.saves, 0);
        assert_eq!(weak.strong_count(), 2);
        a.cancel();
        c.tick(&[]).unwrap();
        assert_eq!(weak.strong_count(), 1);
        drop(c);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn refuses_short_or_unknown_ram_before_dispatch() {
        let bytes = charge(16384, 8192, 8960, 63 << 20, 250000, 4).unwrap();
        let reserve = cow_pool::reserve(16384);
        let check = |free| cow_pool::require(free, &[reserve, bytes]);
        assert!(check(None).is_err());
        assert!(check(Some(bytes + reserve - 1)).is_err());
        assert!(check(Some(bytes + reserve)).is_ok());
        assert!(charge(16384, 0, usize::MAX, 1, 1, 4).is_none());
        assert!(charge(16384, 0, 8960, 63 << 20, 250000, 4).unwrap() > bytes + 210 * 1024 * 1024);
    }

    #[test]
    fn reserved_winners_are_never_selected() {
        let scores = [f32::NAN, 5., 4., 4., f32::INFINITY];
        assert_eq!(argmax_excluding(&scores, &[4, 1, 4]), Some(2));
        assert_eq!(argmax_excluding(&scores, &[1, 2, 3, 4]), None);
        assert_eq!(argmax_excluding(&scores, &[]), Some(4));
        assert_eq!(argmax_excluding(&[f32::NEG_INFINITY], &[]), None);
    }
}

#[cfg(feature = "flash")]
#[test]
#[ignore = "Linux ARM, OXE_MODEL_QWEN4, plain strict CPU graph"]
fn live_independent_roots_match_isolated_logits() {
    use super::super::{Engine, FastMode, Qwen4Engine};
    let path = std::env::var("OXE_MODEL_QWEN4").unwrap();
    let open = || Qwen4Engine::open(std::path::Path::new(&path), 2048, 8, 8).unwrap();
    let prompt: Vec<_> = (1..=515).collect();
    let digest = |row: &[f32]| {
        assert!(row.iter().all(|v| v.is_finite()));
        crate::prefix_store::sha256_hex(
            &row.iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };
    let mut engine = open();
    let mut reference = Vec::new();
    for i in 0..4 {
        engine.reset();
        engine.set_decode_mode(FastMode::Strict);
        engine.prefill(&prompt).unwrap();
        let suffix = vec![100 + i; 65 * i as usize];
        for chunk in suffix.chunks(PREFILL_CHUNK) {
            engine.prefill(chunk).unwrap();
        }
        reference.push(
            (0..90)
                .map(|_| digest(engine.decode(10 + i).unwrap()))
                .collect::<Vec<_>>(),
        );
    }
    drop(engine);
    let mut batch = Qwen4MultiRoot::new(open(), &prompt, 4, 2 << 30).unwrap();
    let ids: Vec<_> = (0..4)
        .map(|i| batch.join(&vec![100 + i; 65 * i as usize]).unwrap())
        .collect();
    let mut cursors = [0; 4];
    for _ in 0..90 {
        let inputs: Vec<_> = ids
            .iter()
            .enumerate()
            .filter(|(_, id)| batch.logits(id).is_some())
            .map(|(i, id)| (id.clone(), 10 + i as u32))
            .collect();
        batch.tick(&inputs).unwrap();
        for (id, t) in inputs {
            let i = (t - 10) as usize;
            assert_eq!(digest(batch.logits(&id).unwrap()), reference[i][cursors[i]]);
            cursors[i] += 1;
        }
    }
    assert!(cursors.iter().all(|&n| n > 64));
}
// HTTP peers own native state, never a copy of the target weights. Only the
// worker holding the engine lock creates, evaluates and drops these contexts.
#[cfg(feature = "flash")]
mod continuous {
    use super::super::{Engine, Qwen4Engine};
    use crate::batch::qwen4_driver::{BatchEngine, ChatState};
    use crate::qwen4_engine::graph_width;
    use crate::{
        cow_pool,
        engine::{EngineError, Result},
    };
    use qwen4exp::graph::GraphCtx;
    use smallvec::SmallVec;

    pub(crate) struct Chat {
        ctx: GraphCtx,
        parent: Vec<f32>,
        logits: Vec<f32>,
    }

    // Recompute the draft KV from verified parent states. Speculative
    // MTP rows beyond this cursor are overwritten on the next proposal.
    fn teach(
        ctx: &mut GraphCtx,
        parent: &mut [f32],
        ids: &[i32],
        hidden: &[f32],
        threads: usize,
    ) -> Result<()> {
        let width = parent.len();
        if width == 0 {
            return Ok(());
        }
        let base = ctx.pos() - ids.len();
        for (chunk, tokens) in ids
            .chunks(crate::qwen4_engine::MTP_CATCHUP_CHUNK)
            .enumerate()
        {
            let start = chunk * crate::qwen4_engine::MTP_CATCHUP_CHUNK;
            let h = &hidden[start * width..(start + tokens.len()) * width];
            let mut inputs = Vec::with_capacity(h.len());
            inputs.extend_from_slice(parent);
            inputs.extend_from_slice(&h[..h.len() - width]);
            ctx.mtp_step(tokens, &inputs, base + start, threads, false, &mut [])
                .map_err(EngineError)?;
            parent.copy_from_slice(&h[h.len() - width..]);
        }
        Ok(())
    }

    fn propose_mtp(
        ctx: &mut GraphCtx,
        parent: &[f32],
        chain: &mut crate::batch::qwen4_driver::Chain,
        threads: usize,
    ) -> Result<()> {
        if parent.is_empty() || chain.neural == 0 {
            return Ok(());
        }
        let mut prev = parent.to_vec();
        let mut next = vec![0.; prev.len()];
        for j in 0..chain.neural {
            let Some((t, _)) = ctx
                .mtp_step(
                    &[chain.tokens[j] as i32],
                    &prev,
                    ctx.pos() + j,
                    threads,
                    true,
                    &mut next,
                )
                .map_err(EngineError)?
            else {
                break;
            };
            if t < 0 || t as usize >= qwen4exp::model::N_VOCAB {
                break;
            }
            chain.tokens.push(t as u32);
            std::mem::swap(&mut prev, &mut next);
        }
        Ok(())
    }

    impl ChatState for Chat {
        fn set_prefill_cancel(
            &mut self,
            flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
        ) {
            // Only the private graph may observe a client abort between nodes.
            // Packed steps retire cancelled clients at their commit boundary.
            self.ctx.set_abort(flag);
        }

        fn cohort_credit(&self) -> usize {
            self.ctx.cohort_credit()
        }
        fn logits(&self) -> &[f32] {
            &self.logits
        }
        fn pos(&self) -> usize {
            self.ctx.pos()
        }
    }

    impl Qwen4Engine {
        fn pause_chat(
            experts: &qwen4exp::qwen4_experts::Qwen4Experts,
            _metal: bool,
        ) -> Result<impl Drop + '_> {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if _metal {
                return experts.pause_for_resident_prefill().map_err(EngineError);
            }
            Ok(experts.pause_prewarm())
        }

        fn new_chat_with_mtp(&self, init_mtp: bool) -> Result<Chat> {
            let experts = self
                ._experts
                .as_deref()
                .ok_or_else(|| EngineError("Qwen4 experts unavailable".into()))?;
            let mut ctx = GraphCtx::try_new_kv_paged(
                &self._model,
                self.context.next_multiple_of(256) as u32,
                self.kv_v_q4,
                self.ctx.peer_pager_config(),
            )
            .map_err(EngineError)?;
            ctx.set_executor_cpus(self.ctx.executor_cpus());
            ctx.set_options(&self.graph_options);
            // SAFETY: the boxed expert arena is stable and the driver drops all
            // peers before releasing the worker. Calls are strictly serialized.
            unsafe {
                ctx.set_expert_fn(
                    Some(qwen4exp::qwen4_experts::Qwen4Experts::callback()),
                    std::ptr::from_ref(experts).cast_mut().cast(),
                );
            }
            ctx.set_expert_async(!experts.oxq2h_configured());
            // The worker owns one device, including all RPC buffers. Peers
            // borrow its callbacks and are dropped before the worker unlocks.
            #[cfg(feature = "flash-npu")]
            Self::attach_npu(&mut ctx, &self._npu, false, 0);
            let parent = if init_mtp {
                ctx.mtp_init().map_err(EngineError)?;
                vec![0.; ctx.h_dim()]
            } else {
                vec![]
            };
            Ok(Chat {
                parent,
                ctx,
                logits: vec![0.; self.n_vocab()],
            })
        }
    }

    // At most one joining graph can own prompt scratch. Larger CPU or
    // Metal calls keep their original grid on the serial path.
    const MAX_JOIN_ROWS: usize = 4096;

    struct ChatBudget {
        state: usize,
        pager: usize,
        hidden: usize,
        vocab: usize,
        metal: bool,
    }

    impl ChatBudget {
        fn bytes(&self, count: usize, shared: usize) -> Option<usize> {
            // Count the retained primary even after its HTTP client retires.
            let limit = if self.metal { 16 } else { 8 };
            if !(1..=limit + 1).contains(&count) || self.state == 0 {
                return None;
            }
            let state = self.state.checked_mul(count)?.checked_sub(shared)?;
            // KV and GDN are in state. Charge graph workspace, index directory,
            // pager staging and an optional MTP bank independently of sharing.
            let workspace: usize = if self.metal { 768 << 20 } else { 192 << 20 };
            let mtp = if self.hidden == 0 { 0 } else { 128 << 20 };
            let lane = workspace
                .checked_add(mtp)?
                .checked_add(self.pager)?
                .checked_add(self.vocab.checked_add(self.hidden)?.checked_mul(4)?)?;
            let prompt = self
                .hidden
                .checked_mul(MAX_JOIN_ROWS + crate::qwen4_engine::MTP_CATCHUP_CHUNK)?
                .checked_add(MAX_JOIN_ROWS)?
                .checked_mul(4)?;
            // Ragged verification holds flat and split rows during commit.
            let verify = self
                .vocab
                .checked_mul(2)?
                .checked_add(self.hidden)?
                .checked_mul(25 * 4)?;
            state
                .checked_add(lane.checked_mul(count)?)?
                .checked_add(512 << 20)?
                .checked_add(prompt)?
                .checked_add(verify)
        }
    }

    impl BatchEngine for Qwen4Engine {
        type Chat = Chat;
        fn continuous_cpu(&self) -> bool {
            // Quantum forks are a separate CPU-only API.
            cfg!(all(target_os = "linux", target_arch = "aarch64"))
                && !self.npu_active()
                && self.continuous_http()
        }

        fn continuous_http(&self) -> bool {
            (cfg!(all(target_os = "linux", target_arch = "aarch64"))
                || (cfg!(all(target_os = "macos", target_arch = "aarch64"))
                    && self.use_metal_steps()
                    && !self.ctx.is_kv_paged()
                    && self.context <= 65536
                    && std::env::var("OXE_QWEN4_METAL_SWARM").as_deref() == Ok("1")))
                && !self.sleeping
                && self._gpu.is_none()
                && self.profile_graph.is_none()
                && self._experts.is_some()
        }

        fn chat_fits(&self, count: usize, history: usize, shared: usize) -> bool {
            let pager = self.ctx.kv_pager_budget().map_or(0, |b| b.total_ram_bytes);
            let budget = ChatBudget {
                state: self.ctx.state_bytes(),
                pager,
                hidden: if self.mtp.is_some() {
                    self.ctx.h_dim()
                } else {
                    0
                },
                vocab: self.n_vocab(),
                metal: self.use_metal_steps(),
            };
            let Some(bytes) = budget.bytes(count, shared.saturating_add(self.ctx.cohort_credit()))
            else {
                return false;
            };
            let Some(experts) = self._experts.as_deref() else {
                return false;
            };
            let pending = experts.pending_arena_bytes();
            cow_pool::require(
                cow_pool::headroom(),
                &[cow_pool::reserve(self.context), pending, bytes, history],
            )
            .is_ok()
        }

        fn chat_pass_width(&self) -> usize {
            graph_width(self.npu_active(), self.w4a8_available())
        }

        fn chat_prefill_fits(&self, prompt: usize, step: usize) -> bool {
            // A large cold Metal submission can cross the worker's normal
            // cancellation grid. Keep that schedule on the resident path.
            self.layer_major_chunk(prompt).is_none()
                && (!self.use_metal_steps() || prompt <= step)
                && prompt.min(step).min(self.chat_pass_width()) <= MAX_JOIN_ROWS
        }

        fn fork_chats(&self, count: usize, _limit: usize) -> Result<Vec<Chat>> {
            (0..count)
                .map(|_| {
                    let mut peer = self.new_chat_with_mtp(false)?;
                    peer.ctx.copy_state_from(&self.ctx).map_err(EngineError)?;
                    // A target-only fork has no independent draft prefix.
                    peer.parent.clear();
                    Ok(peer)
                })
                .collect()
        }

        fn new_chat(&self) -> Result<Chat> {
            self.new_chat_with_mtp(self.mtp.is_some())
        }

        fn chat_prefill(&self, chat: &mut Chat, tokens: &[u32], last: bool) -> Result<()> {
            let _pause = Self::pause_chat(
                self._experts.as_deref().expect("chat admission"),
                self.use_metal_steps(),
            )?;
            if !(1..=MAX_JOIN_ROWS).contains(&tokens.len())
                || tokens.len() > self.chat_pass_width()
                || tokens.len() > self.context.saturating_sub(chat.pos())
            {
                return Err(EngineError("invalid Qwen4 joining pass".into()));
            }
            let ids: Vec<_> = tokens.iter().map(|&t| t as i32).collect();
            let threads =
                qwen4exp::graph::active_threads(ids.len(), self.threads, self.threads_prompt);
            #[cfg(feature = "flash-npu")]
            let lease =
                Self::prefill_lease(self._npu.as_deref(), self._experts.as_deref(), ids.len());
            if !chat.parent.is_empty() {
                let len = ids
                    .len()
                    .checked_mul(chat.parent.len())
                    .ok_or_else(|| EngineError("Qwen4 MTP staging overflow".into()))?;
                let mut hidden = vec![0.; len];
                if last {
                    chat.ctx
                        .decode_h(&ids, threads, &mut chat.logits, &mut hidden)
                        .map_err(EngineError)?;
                } else {
                    chat.ctx
                        .decode_h_quiet(&ids, threads, &mut hidden)
                        .map_err(EngineError)?;
                }
                teach(&mut chat.ctx, &mut chat.parent, &ids, &hidden, threads)?;
                if last {
                    chat.ctx.release_prefill_scratch();
                }
            } else if last {
                chat.ctx
                    .decode(&ids, threads, &mut chat.logits, None)
                    .map_err(EngineError)?;
                chat.ctx.release_prefill_scratch();
            } else {
                chat.ctx.decode_quiet(&ids, threads).map_err(EngineError)?;
            }
            #[cfg(feature = "flash-npu")]
            {
                drop(lease);
                if let Some(npu) = &self._npu {
                    npu.check_moe_arithmetic().map_err(EngineError)?;
                }
            }
            Ok(())
        }

        fn neural_depth(&self) -> usize {
            self.mtp.as_ref().map_or(0, |m| m.max_depth)
        }
        fn reset_after_batch(&self) -> bool {
            self.dflash2.is_some()
        }
        fn ragged(&self) -> bool {
            true
        }
        fn row_limit(&self) -> usize {
            25
        }
        fn chat_step(
            &mut self,
            primary: bool,
            peers: &mut [&mut Chat],
            chains: &mut [crate::batch::qwen4_driver::Chain],
        ) -> Result<Vec<Vec<Vec<f32>>>> {
            if primary {
                self.flush_mtp_catchup()?;
            }
            let offset = usize::from(primary);
            if primary {
                if let Some(m) = self.mtp.as_ref().filter(|m| m.synced) {
                    propose_mtp(&mut self.ctx, &m.pending_h, &mut chains[0], self.threads)?;
                }
            }
            for (peer, chain) in peers.iter_mut().zip(&mut chains[offset..]) {
                propose_mtp(&mut peer.ctx, &peer.parent, chain, self.threads)?;
            }
            let mut hidden = if self.mtp.is_some() {
                vec![Vec::new(); chains.len()]
            } else {
                vec![]
            };
            let pause = Self::pause_chat(
                self._experts.as_deref().expect("chat admission"),
                self.use_metal_steps(),
            )?;
            let mut contexts: Vec<_> = primary
                .then_some(&mut self.ctx)
                .into_iter()
                .chain(peers.iter_mut().map(|p| &mut p.ctx))
                .collect();
            let ids: Vec<_> = chains.iter().map(|c| c.tokens.as_slice()).collect();
            let threads = qwen4exp::graph::active_threads(
                ids.iter().map(|c| c.len()).sum(),
                self.threads,
                self.threads_batch,
            );
            let scores = GraphCtx::step_ragged(&mut contexts, &ids, threads, &mut hidden)
                .map_err(EngineError)?;
            drop(contexts);
            drop(pause);
            for (i, h) in hidden.iter().enumerate() {
                let tokens: Vec<_> = ids[i][..scores[i].len()]
                    .iter()
                    .map(|&t| t as i32)
                    .collect();
                if i < offset {
                    if let Some(m) = self.mtp.as_mut().filter(|m| m.synced) {
                        m.invalidate();
                        teach(&mut self.ctx, &mut m.pending_h, &tokens, h, threads)?;
                        m.synced = true;
                    }
                } else {
                    let peer = &mut peers[i - offset];
                    teach(&mut peer.ctx, &mut peer.parent, &tokens, h, threads)?;
                }
            }
            if primary {
                self.spec_win.invalidate();
                self.logits_dirty_row = None;
                self.logits.clone_from(scores[0].last().unwrap());
                let kept = &ids[0][..scores[0].len()];
                if !self.pending_history {
                    self.lookup.extend(kept);
                }
                self.observe_workspace_sam(kept);
            }
            for (chat, rows) in peers.iter_mut().zip(&scores[usize::from(primary)..]) {
                chat.logits.clone_from(rows.last().unwrap());
            }
            Ok(scores)
        }
        fn chat_decode<'a>(
            &mut self,
            primary: Option<u32>,
            peers: impl Iterator<Item = (&'a mut Chat, u32)>,
        ) -> Result<&[f32]> {
            self.chat_decode_output(primary, peers, None)
        }
        fn chat_decode_output<'a>(
            &mut self,
            primary: Option<u32>,
            peers: impl Iterator<Item = (&'a mut Chat, u32)>,
            winners: Option<&mut Vec<u32>>,
        ) -> Result<&[f32]> {
            let pause = Self::pause_chat(
                self._experts.as_deref().expect("chat admission"),
                self.use_metal_steps(),
            )?;
            let mut rows = SmallVec::<[_; 8]>::new();
            if let Some(token) = primary {
                rows.push((&mut self.ctx, token, self.logits.as_mut_slice()));
            }
            for (chat, token) in peers {
                chat.parent.clear();
                rows.push((&mut chat.ctx, token, chat.logits.as_mut_slice()));
            }
            let threads =
                qwen4exp::graph::active_threads(rows.len(), self.threads, self.threads_batch);
            let guard = self
                ._experts
                .as_ref()
                .filter(|_| {
                    rows.len() > 1 && std::env::var("OXE_EXPERT_RENDEZVOUS").as_deref() == Ok("1")
                })
                .map(|e| e.rendezvous());
            let compact = winners.is_some() && compact_metal_enabled();
            GraphCtx::step_multi_output(&mut rows, threads, winners.filter(|_| compact))
                .map_err(EngineError)?;
            drop(guard);
            drop(rows);
            drop(pause);
            if let Some(t) = primary {
                if let Some(m) = &mut self.mtp {
                    m.invalidate();
                }
                self.spec_win.invalidate();
                self.logits_dirty_row = None;
                if !self.pending_history {
                    self.lookup.extend(&[t]);
                }
                self.observe_workspace_sam(&[t]);
            }
            Ok(&self.logits)
        }
    }

    fn compact_metal_enabled() -> bool {
        cfg!(all(target_os = "macos", target_arch = "aarch64"))
            && matches!(
                std::env::var("OXE_METAL_BATCH_QSA").as_deref(),
                Err(std::env::VarError::NotPresent) | Ok("1")
            )
    }

    #[test]
    fn private_graph_budget_checks_capacity_overflow_and_shared_credit() {
        let mut budget = ChatBudget {
            state: 64 << 20,
            pager: 32 << 20,
            hidden: 0,
            vocab: 248320,
            metal: false,
        };
        let two = budget.bytes(2, 0).unwrap();
        let eight = budget.bytes(8, 0).unwrap();
        assert!(eight - two >= 6 * (budget.state + budget.pager + (192 << 20)));
        assert_eq!(budget.bytes(8, 1024), Some(eight - 1024));
        assert_eq!(budget.bytes(2, usize::MAX), None);
        assert_eq!(budget.bytes(10, 0), None);
        budget.hidden = 8192;
        assert!(budget.bytes(2, 0).unwrap() > two + (256 << 20));
        budget.metal = true;
        assert!(budget.bytes(16, 0).is_some());
        budget.pager = usize::MAX;
        assert_eq!(budget.bytes(2, 0), None);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "resident Qwen4, OXE_MODEL_QWEN4 and OXE_QWEN4_METAL_SWARM=1"]
    fn metal_swarm_greedy() {
        use crate::{engine::FastMode, sampling::argmax};
        let path = std::env::var("OXE_MODEL_QWEN4").unwrap();
        let mut e = Qwen4Engine::open(std::path::Path::new(&path), 512, 8, 8).unwrap();
        assert!(e.continuous_http() && e.use_metal_steps());
        e.set_decode_mode(FastMode::Strict);
        let prompts: Vec<Vec<_>> = (0..16)
            .map(|i| (1..=16 + i).map(|t| t + 100 * i).collect())
            .collect();
        let mut reference = Vec::new();
        for prompt in &prompts {
            e.reset();
            let mut rows = vec![e.prefill(prompt).unwrap().to_vec()];
            for _ in 0..8 {
                rows.push(e.decode(argmax(rows.last().unwrap())).unwrap().to_vec());
            }
            assert!(rows.iter().flatten().all(|v| v.is_finite()));
            reference.push(rows);
        }
        assert_ne!(e.ctx.metal_step_widths() & 2, 0);
        let check = |row: &[f32], i: usize, t: usize| {
            let expected = &reference[i][t];
            assert_eq!(row.len(), expected.len());
            assert!(
                row.iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "slot {i} step {t}"
            );
            argmax(row)
        };
        for width in [1, 2, 4, 8, 16] {
            e.reset();
            if !e.chat_fits(width, 0, 0) && width == 16 {
                println!("B=16 skipped by memory admission");
                continue;
            }
            assert!(e.chat_fits(width, 0, 0));
            let mut next = vec![check(e.prefill(&prompts[0]).unwrap(), 0, 0)];
            let mut peers = Vec::new();
            for (i, prompt) in prompts.iter().enumerate().take(width).skip(1) {
                let mut c = e.new_chat().unwrap();
                e.chat_prefill(&mut c, prompt, true).unwrap();
                next.push(check(c.logits(), i, 0));
                peers.push(c);
            }
            let mut elapsed = std::time::Duration::ZERO;
            unsafe extern "C" {
                fn oxe_mlx_allocated_bytes() -> usize;
            }
            // SAFETY: process-wide allocation query takes no pointers.
            let allocated = || unsafe { oxe_mlx_allocated_bytes() };
            let mut warm = 0;
            let mut winners = Vec::new();
            for (tick, _) in reference[0].iter().enumerate().skip(1) {
                let start = std::time::Instant::now();
                let primary = e
                    .chat_decode_output(
                        Some(next[0]),
                        peers.iter_mut().zip(next[1..].iter().copied()),
                        (width > 1 && tick > 4 && compact_metal_enabled()).then_some(&mut winners),
                    )
                    .unwrap();
                elapsed += start.elapsed();
                if tick == 4 {
                    warm = allocated();
                }
                if !winners.is_empty() {
                    for (i, &id) in winners.iter().enumerate() {
                        assert_eq!(id, argmax(&reference[i][tick]));
                        next[i] = id;
                    }
                    continue;
                }
                for (i, row) in std::iter::once(primary)
                    .chain(peers.iter().map(ChatState::logits))
                    .enumerate()
                {
                    next[i] = check(row, i, tick);
                }
            }
            let growth = allocated() as i64 - warm as i64;
            assert_eq!(growth, 0, "Metal allocation growth B={width}");
            println!(
                "B={width} growth={growth} parity passed, 8 ticks {:.3} aggregate tok/s",
                (8 * width) as f64 / elapsed.as_secs_f64()
            );
        }
    }

    #[cfg(feature = "flash-npu-device")]
    #[test]
    #[ignore = "dedicated device with OXE_MODEL_QWEN4 and Hexagon prefill"]
    fn live_npu_chat_parity() {
        use crate::{engine::FastMode, sampling::argmax};
        let path = std::env::var("OXE_MODEL_QWEN4").unwrap();
        let mut e = Qwen4Engine::open_with_mtp_and_npu(
            std::path::Path::new(&path),
            512,
            8,
            10,
            0,
            &[],
            Some("device"),
        )
        .unwrap();
        assert!(e.npu_active() && e.continuous_http() && !e.continuous_cpu());
        e.set_decode_mode(FastMode::Strict);
        let p: Vec<u32> = (1..=70).collect();
        let q: Vec<u32> = (700..771).collect();
        let mut mismatch = None;
        let mut reference = Vec::new();
        for prompt in [&p, &q] {
            e.reset();
            let mut rows = vec![e.prefill(prompt).unwrap().to_vec()];
            for _ in 0..16 {
                let tok = argmax(rows.last().unwrap());
                rows.push(e.decode(tok).unwrap().to_vec());
            }
            reference.push(rows);
        }
        e.reset();
        let a = e.prefill(&p).unwrap();
        let mut first = argmax(a);
        assert!(a == reference[0][0]);
        assert!(e.chat_fits(2, 0, 0));
        let mut chat = e.new_chat().unwrap();
        e.chat_prefill(&mut chat, &q, true).unwrap();
        assert!(chat.logits() == reference[1][0]);
        for (t, (left, right)) in reference[0].iter().zip(&reference[1]).enumerate().skip(1) {
            let second = argmax(chat.logits());
            let actual = e
                .chat_decode(Some(first), std::iter::once((&mut chat, second)))
                .unwrap();
            for (i, (row, target)) in [(actual, left), (chat.logits(), right)]
                .into_iter()
                .enumerate()
            {
                assert_eq!(row.len(), target.len());
                if let Some(id) = row
                    .iter()
                    .zip(target)
                    .position(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
                {
                    mismatch = Some((t, i, id));
                    break;
                }
            }
            if mismatch.is_some() {
                break;
            }
            first = argmax(actual);
        }
        drop(chat);
        e.release_accelerators().unwrap();
        assert_eq!(mismatch, None, "first differing step, client and token");
    }

    #[test]
    #[ignore = "Linux ARM with OXE_MODEL_QWEN4 and enough RAM for four resident contexts"]
    fn live_chat_step_matches_solo_greedy_trajectories() {
        use crate::{engine::FastMode, sampling::argmax};
        use sha2::{Digest, Sha256};

        let path = std::env::var("OXE_MODEL_QWEN4").unwrap();
        let mut e = Qwen4Engine::open(std::path::Path::new(&path), 4096, 8, 8).unwrap();
        assert!(e.continuous_cpu() && e.chat_fits(4, 0, 0));
        e.set_decode_mode(FastMode::Strict);
        let signature = |row: &[f32]| {
            let mut h = Sha256::new();
            for x in row {
                assert!(x.is_finite());
                h.update(x.to_le_bytes());
            }
            (argmax(row), h.finalize())
        };
        // Cross the QSA selection threshold at different times and join
        // the final two conversations after the first pair has advanced.
        let hybrid = std::env::var("OXE_QWEN4_HYBRID_COHORT")
            .or_else(|_| std::env::var("OXE_COHORT_KV_HYBRID"))
            .as_deref()
            == Ok("1");
        let prompts: Vec<Vec<_>> = (0..4)
            .map(|i| {
                (1..=2045 + i)
                    .map(|t| if hybrid && t <= 2040 { t } else { t + 100 * i })
                    .collect()
            })
            .collect();
        let mut reference = Vec::new();
        for prompt in &prompts {
            e.reset();
            let mut rows = vec![signature(e.prefill(prompt).unwrap())];
            for _ in 0..8 {
                rows.push(signature(e.decode(rows.last().unwrap().0).unwrap()));
            }
            reference.push(rows);
        }
        e.reset();
        let mut next = [0; 4];
        let mut peers = Vec::new();
        let mut cursor = [0; 4];
        let first = signature(e.prefill(&prompts[0]).unwrap());
        assert_eq!(first, reference[0][0]);
        next[0] = first.0;
        for tick in 0..8 {
            let width = if tick < 3 { 2 } else { 4 };
            while peers.len() + 1 < width {
                let i = peers.len() + 1;
                let mut c = e.new_chat().unwrap();
                e.chat_prefill(&mut c, &prompts[i], true).unwrap();
                let row = signature(c.logits());
                assert_eq!(row, reference[i][0]);
                next[i] = row.0;
                peers.push(c);
            }
            let primary = e
                .chat_decode(
                    Some(next[0]),
                    peers.iter_mut().zip(next[1..].iter().copied()),
                )
                .unwrap();
            for (i, row) in std::iter::once(primary)
                .chain(peers.iter().map(ChatState::logits))
                .enumerate()
            {
                cursor[i] += 1;
                let actual = signature(row);
                assert_eq!(actual, reference[i][cursor[i]], "chat {i} tick {tick}");
                next[i] = actual.0;
            }
            if hybrid {
                assert!(e.ctx.cohort_credit() > 0);
                assert!(peers.iter().all(|c| c.cohort_credit() > 0));
            }
        }
    }
}
