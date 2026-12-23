//! Synchronous replay. A callback must finish its accesses before returning.
//! Wait and signal are local dependency IDs, with zero denoting no dependency.
//! The builder resolves them to execution order once, before any dispatch.
use crate::receipt::KernelId;
use std::collections::{BTreeMap, VecDeque};
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct Span {
    pub offset: u64,
    pub len: u64,
}
impl Span {
    fn end(self) -> u128 {
        u128::from(self.offset) + u128::from(self.len)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Capacity,
    Bounds,
    Overlap,
    DuplicateSignal,
    MissingSignal,
    Cycle,
    Kernel,
}
pub type HostFn = fn(&TapeStep, &mut [u8]) -> Result<(), Error>;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct TapeStep {
    pub run: HostFn,
    pub operands: Span,
    pub scratch: Span,
    pub kernel: KernelId,
    pub wait: u32,
    pub signal: u32,
    pub bounds_id: u32,
    pub receipt_id: u32,
}
const _: () = assert!(std::mem::size_of::<TapeStep>() == 64);

pub struct TapeBuilder<'a> {
    bounds: &'a [Span],
    limit: usize,
    steps: Vec<TapeStep>,
    required: usize,
}
impl<'a> TapeBuilder<'a> {
    pub fn new(bounds: &'a [Span], max_steps: usize) -> Self {
        Self {
            bounds,
            limit: max_steps,
            steps: vec![],
            required: 0,
        }
    }
    pub fn push(&mut self, s: TapeStep) -> Result<(), Error> {
        if self.steps.len() >= self.limit {
            return Err(Error::Capacity);
        }
        let bound = *self.bounds.get(s.bounds_id as usize).ok_or(Error::Bounds)?;
        if bound.end() > isize::MAX as u128 {
            return Err(Error::Bounds);
        }
        let (a, b) = (s.operands, s.scratch);
        for span in [a, b] {
            if span.offset < bound.offset || span.end() > bound.end() {
                return Err(Error::Bounds);
            }
        }
        if a.len != 0
            && b.len != 0
            && u128::from(a.offset) < b.end()
            && u128::from(b.offset) < a.end()
        {
            return Err(Error::Overlap);
        }
        self.required = self.required.max(a.end().max(b.end()) as usize);
        self.steps.try_reserve(1).map_err(|_| Error::Capacity)?;
        self.steps.push(s);
        Ok(())
    }
    /// Stable FIFO order among ready steps. Encode ordering for shared writes
    /// with explicit dependencies. Scratch may be reused after a callback.
    pub fn build(self) -> Result<ExecutableTape, Error> {
        let mut producers = BTreeMap::new();
        let mut ready = VecDeque::new();
        let mut followers = vec![vec![]; self.steps.len()];
        for (i, s) in self.steps.iter().enumerate() {
            if s.signal != 0 && producers.insert(s.signal, i).is_some() {
                return Err(Error::DuplicateSignal);
            }
        }
        for (i, s) in self.steps.iter().enumerate() {
            if s.wait == 0 {
                ready.push_back(i)
            } else {
                let &p = producers.get(&s.wait).ok_or(Error::MissingSignal)?;
                followers[p].push(i);
            }
        }
        let mut steps = Vec::with_capacity(self.steps.len());
        while let Some(i) = ready.pop_front() {
            steps.push(self.steps[i]);
            ready.extend(followers[i].iter().copied());
        }
        if steps.len() != self.steps.len() {
            return Err(Error::Cycle);
        }
        Ok(ExecutableTape {
            steps: steps.into_boxed_slice(),
            required: self.required,
        })
    }
}
pub struct ExecutableTape {
    steps: Box<[TapeStep]>,
    required: usize,
}
impl ExecutableTape {
    /// No allocation or synchronization in dispatch. Callbacks are responsible
    /// for the same contract and for honoring the validated spans.
    #[inline]
    pub fn execute(&self, arena: &mut [u8]) -> Result<(), Error> {
        if arena.len() < self.required {
            return Err(Error::Bounds);
        }
        for s in &self.steps {
            (s.run)(s, arena)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn step(wait: u32, signal: u32) -> TapeStep {
        TapeStep {
            run: |s, a| {
                a[0] = a[0] * 10 + s.signal as u8;
                Ok(())
            },
            operands: Span { offset: 0, len: 1 },
            scratch: Span { offset: 1, len: 1 },
            kernel: KernelId(1.try_into().unwrap()),
            wait,
            signal,
            bounds_id: 0,
            receipt_id: 0,
        }
    }
    const BOUNDS: &[Span] = &[Span { offset: 0, len: 2 }];
    #[test]
    fn layout_and_order() {
        assert_eq!(size_of::<TapeStep>(), 64);
        assert_eq!(align_of::<TapeStep>(), 64);
        let mut b = TapeBuilder::new(BOUNDS, 2);
        b.push(step(1, 2)).unwrap();
        b.push(step(0, 1)).unwrap();
        let tape = b.build().unwrap();
        assert_eq!(tape.execute(&mut [0]), Err(Error::Bounds));
        let mut a = [0; 2];
        tape.execute(&mut a).unwrap();
        assert_eq!(a[0], 12);
    }
    #[test]
    #[ignore = "release timing, run alone"]
    fn dispatch_ledger() {
        use crate::receipt::{CriticalPathLedger, RequestClock};
        use std::{hint::black_box, time::Instant};
        const OPS: usize = 256;
        const REPEATS: usize = 65536;
        let mut builder = TapeBuilder::new(BOUNDS, OPS);
        for i in 0..OPS {
            let mut s = step(i as u32, i as u32 + 1);
            s.run = |s, _| {
                black_box(s.kernel);
                Ok(())
            };
            builder.push(s).unwrap();
        }
        let tape = builder.build().unwrap();
        let mut arena = [0; 2];
        let clock = RequestClock::start();
        let cpu = Instant::now();
        for _ in 0..REPEATS {
            black_box(&tape).execute(black_box(&mut arena)).unwrap();
        }
        let elapsed = cpu.elapsed();
        let mut ledger = clock.finish();
        ledger.cpu_only_ns = elapsed.as_nanos().try_into().unwrap();
        let ns = ledger.cpu_only_ns as f64 / (OPS * REPEATS) as f64;
        println!(
            "ops={} dispatch={ns:.4} ns/op unexplained={:.6}% {ledger:?}",
            OPS * REPEATS,
            ledger.unexplained_pct()
        );
        assert!(ns < 1000.);
        assert!(ledger.meets_accounting_gate(CriticalPathLedger::MAX_UNEXPLAINED_PCT));
    }
    #[test]
    fn malformed() {
        for (pair, error) in [
            ([step(2, 1), step(1, 2)], Error::Cycle),
            ([step(0, 1), step(1, 1)], Error::DuplicateSignal),
            ([step(0, 1), step(3, 2)], Error::MissingSignal),
        ] {
            let mut b = TapeBuilder::new(BOUNDS, 2);
            for s in pair {
                b.push(s).unwrap();
            }
            assert_eq!(b.build().err(), Some(error));
        }
        let mut b = TapeBuilder::new(BOUNDS, 1);
        let mut s = step(0, 1);
        s.scratch = s.operands;
        assert_eq!(b.push(s), Err(Error::Overlap));
        s.scratch.offset = u64::MAX;
        assert_eq!(b.push(s), Err(Error::Bounds));
    }
}
