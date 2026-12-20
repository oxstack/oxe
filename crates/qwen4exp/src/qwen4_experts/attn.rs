//! One outstanding prediction per serial decode graph. The pool owns the
//! underlying I/O even on cancellation, exactly as for cross-layer lookahead.
use super::*;

const SUBMIT: i32 = 0x4150;
const OBSERVE: i32 = 0x4151;

#[derive(Default, Copy, Clone, Debug)]
pub struct AttnPrefetchStats {
    pub attn_prefetch_layers: u64,
    pub attn_prefetch_submitted: u64,
    pub attn_prefetch_hits: u64,
}

#[derive(Default, PartialEq)]
pub(super) enum Mode {
    #[default]
    Off,
    Auto,
    On,
}

struct State {
    quiet: u8,
    submitted: [u64; EXPERTS / 64],
    advised: [[u64; EXPERTS / 64]; LAYERS],
    completions: io::HintPool,
}

impl Default for State {
    fn default() -> Self {
        Self {
            quiet: 0,
            submitted: [0; EXPERTS / 64],
            advised: [[0; EXPERTS / 64]; LAYERS],
            completions: Default::default(),
        }
    }
}

#[derive(Default)]
pub(super) struct Planner {
    #[cfg(target_os = "linux")]
    pub(super) file: std::sync::OnceLock<File>,
    pub(super) mode: Mode,
    state: UnsafeCell<State>,
    layers: AtomicU64,
    submitted: AtomicU64,
    hits: AtomicU64,
}

impl Planner {
    pub(super) fn from_env() -> Self {
        Self {
            mode: match std::env::var("OXE_QWEN4_ATTN_PREFETCH").as_deref() {
                Ok("off") => Mode::Off,
                Ok("on") => Mode::On,
                _ => Mode::Auto,
            },
            ..Self::default()
        }
    }

    // Only at quiescent arena discard or mode change.
    pub(super) unsafe fn reset(&self) {
        let s = &mut *self.state.get();
        s.quiet = 0;
        s.submitted.fill(0);
        s.advised.fill([0; EXPERTS / 64]);
    }
}

impl Qwen4Experts {
    pub fn attn_prefetch_stats(&self) -> AttnPrefetchStats {
        AttnPrefetchStats {
            attn_prefetch_layers: self.attn.layers.load(Relaxed),
            attn_prefetch_submitted: self.attn.submitted.load(Relaxed),
            attn_prefetch_hits: self.attn.hits.load(Relaxed),
        }
    }

    // FG_EXP_CAP runs on the engine thread before dispatch. The two private
    // callbacks run only on worker zero, before any demand lookup. Other
    // callbacks (including multi-chat and verify) never touch this state.
    pub(super) unsafe fn attn_callback(&self, c: &FgExpertCall) -> bool {
        if self.attn.mode == Mode::Off {
            return false;
        }
        if c.kind == FG_EXP_CAP && c.dst_nb1 == 2 * size_of::<f32>() {
            let state = &mut *self.attn.state.get();
            state.submitted.fill(0); // abandon credit after an aborted graph
            *c.dst.add(1) = self.gate(state, 0);
            return false;
        }
        if !matches!(c.kind, SUBMIT | OBSERVE) {
            return false;
        }
        let l = c.il as usize;
        if l >= LAYERS
            || l >= self.geom.len()
            || c.ids.is_null()
            || c.ids_nb1 < TOP_K * size_of::<i32>()
        {
            return true;
        }
        let ids = &*c.ids.cast::<[i32; TOP_K]>();
        let s = &mut *self.attn.state.get();
        if c.kind == SUBMIT {
            self.submit(s, l, ids);
        } else {
            self.observe(s, l, ids);
            *c.dst = self.gate(s, l + 1);
        }
        true
    }

    unsafe fn gate(&self, s: &State, l: usize) -> f32 {
        // A low-rank substitute depends on residency. Never change its inputs.
        // -1 keeps the cached graph switchable while disabling both the
        // extra router and per-layer observation for the entire step.
        if self.stq.active() {
            if !cfg!(target_os = "linux") {
                return -1.0;
            }
        } else if self.lowrank.is_some()
            || (self.attn.mode == Mode::Auto && self.is_fully_resident())
        {
            return -1.0;
        }
        if self.attn.mode == Mode::Auto
            && (s.quiet >= 16
                || (!self.stq.active()
                    && (&*self.pools.get())
                        .get(l)
                        .is_some_and(|p| p.n == EXPERTS || p.staging_limit == 0)))
        {
            return 1.0;
        }
        2.0
    }

    unsafe fn submit(&self, s: &mut State, l: usize, ids: &[i32; TOP_K]) {
        self.attn.layers.fetch_add(1, Relaxed);
        let bits = &mut s.submitted;
        bits.fill(0);
        if self.stq.active() {
            #[cfg(target_os = "linux")]
            for &id in ids {
                let e = id as usize;
                if e >= EXPERTS {
                    continue;
                }
                let mask = 1 << (e % 64);
                let word = &mut s.advised[l][e / 64];
                if *word & mask == 0
                    && self
                        .attn
                        .file
                        .get()
                        .is_some_and(|file| self.stq.advise_expert(file, l, e))
                {
                    *word |= mask;
                    bits[e / 64] |= mask;
                }
            }
        } else {
            let pool = &mut (&mut *self.pools.get())[l];
            self.io.try_hints(&mut s.completions, TOP_K, |i| {
                let e = ids[i] as usize;
                let req = pool.plan_prediction(e, self.sidecar_fd, &self.geom[l], true)?;
                bits[e / 64] |= 1 << (e % 64);
                Some(req)
            });
        }
        self.attn.submitted.fetch_add(
            bits.iter().map(|w| u64::from(w.count_ones())).sum(),
            Relaxed,
        );
    }

    unsafe fn observe(&self, s: &mut State, l: usize, ids: &[i32; TOP_K]) {
        let mut miss = false;
        let mut hits = 0;
        for &id in ids {
            let e = id as usize;
            if e >= EXPERTS {
                continue;
            }
            let mask = 1 << (e % 64);
            let word = &mut s.submitted[e / 64];
            if *word & mask != 0 {
                hits += 1;
                *word &= !mask;
                miss = true;
            }
            if self.stq.active() {
                let known = &mut s.advised[l][e / 64];
                miss |= *known & mask == 0;
                *known |= mask;
            } else {
                miss |= !(&*self.pools.get())[l].is_resident(e);
            }
        }
        s.submitted.fill(0);
        if hits > 0 {
            self.attn.hits.fetch_add(hits, Relaxed);
        }
        s.quiet = if miss { 0 } else { s.quiet.saturating_add(1) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4_experts::mid_verify_tests::prewarm_fixture;

    const IDS: [i32; TOP_K] = [0, 1, 2, 3, 4, 5, 6, 7];

    // Drive the same CAP / submit / observe handshake as the C++ graph.
    fn step(exp: &Qwen4Experts, actual: &[i32; TOP_K], abort: bool) -> f32 {
        let mut cap = [0.0; 2];
        // SAFETY: the callback consumes only these initialized fields, using
        // the live arrays synchronously on this single planner thread.
        unsafe {
            let mut call: FgExpertCall = std::mem::zeroed();
            call.kind = FG_EXP_CAP;
            call.n_tokens = 1;
            call.nth = 1;
            call.dst = cap.as_mut_ptr();
            call.dst_nb1 = size_of_val(&cap);
            call.ids = IDS.as_ptr();
            call.ids_nb1 = size_of_val(&IDS);
            let before = crate::stq::allocations();
            assert!(!exp.attn_callback(&call));
            let gate = cap[1];
            if gate == 2.0 {
                call.kind = SUBMIT;
                assert!(exp.attn_callback(&call));
            }
            if gate > 0.0 && !abort {
                call.kind = OBSERVE;
                call.ids = actual.as_ptr();
                assert!(exp.attn_callback(&call));
            }
            assert_eq!(crate::stq::allocations(), before);
            gate
        }
    }

    #[test]
    fn native_reads_and_abort() {
        let mut exp = prewarm_fixture();
        exp.geom[0].gate_w = W::Iq4Xs;
        assert_eq!(step(&exp, &IDS, false), 0.);
        exp.attn.mode = Mode::Auto;
        assert_eq!(step(&exp, &IDS, false), -1.);
        assert_eq!(exp.attn_prefetch_stats().attn_prefetch_layers, 0);
        exp.attn.mode = Mode::On;
        // A busy queue is allowed to decline a submission.
        for _ in 0..100 {
            step(&exp, &IDS, false);
            if exp.attn_prefetch_stats().attn_prefetch_submitted != 0 {
                break;
            }
            std::thread::yield_now();
        }
        let stats = exp.attn_prefetch_stats();
        assert_eq!(stats.attn_prefetch_submitted, 8);
        assert_eq!(stats.attn_prefetch_hits, 8);
        let pool = &exp.pools.get_mut()[0];
        for e in 0..TOP_K {
            let deadline = Instant::now() + Duration::from_secs(5);
            while !pool.is_resident(e) {
                assert!(Instant::now() < deadline);
                std::thread::yield_now();
            }
            let mut expected = [0; 136];
            expected[0] = e as u8;
            expected[1] = 0x20;
            expected[8..].fill(e as u8);
            // SAFETY: each READY direct-mapped slot holds a full 4096-byte
            // record including the fixture's leading IQ4_XS block.
            let actual = unsafe { std::slice::from_raw_parts(pool.slot_ptr(e), 136) };
            let decode = |record: &[u8]| {
                let mut row = [0.; 256];
                crate::stq::expand(23, record, &mut row).unwrap();
                row.map(f32::to_bits)
            };
            assert_eq!(decode(actual), decode(&expected));
        }
        step(&exp, &IDS, false);
        assert_eq!(exp.attn_prefetch_stats().attn_prefetch_submitted, 8);
        exp.release_cpu_arena(false).unwrap();
        for _ in 0..100 {
            step(&exp, &IDS, true);
            if exp.attn_prefetch_stats().attn_prefetch_submitted > 8 {
                break;
            }
        }
        assert!(exp.attn_prefetch_stats().attn_prefetch_submitted > 8);
        exp.release_cpu_arena(false).unwrap();
        assert!(exp.pools.get_mut()[0]
            .state
            .iter()
            .all(|st| st.load(Acquire) != PENDING));
        assert_eq!(exp.attn_prefetch_stats().attn_prefetch_hits, 8);
    }

    #[test]
    fn partial_pool_preserves_demand_and_limits_pending_reads() {
        let mut exp = prewarm_fixture();
        exp.attn.mode = Mode::Auto;
        exp.quota_per_layer = 64;
        let pool = &mut exp.pools.get_mut()[0];
        *pool = LayerPool::new(pool.slot, 64, pool.cpu_base);
        for slot in 0..pool.n - 2 {
            let e = slot + TOP_K;
            pool.owner[slot] = e as i32;
            pool.map[e] = slot as i32;
            pool.stamp[slot] = 1;
            pool.state[slot].store(READY, Release);
        }
        for _ in 0..100 {
            step(&exp, &IDS, false);
            if exp.attn_prefetch_stats().attn_prefetch_submitted != 0 {
                break;
            }
            std::thread::yield_now();
        }
        let stats = exp.attn_prefetch_stats();
        assert_eq!(stats.attn_prefetch_submitted, 2);
        assert_eq!(stats.attn_prefetch_hits, 2);
        let pool = &exp.pools.get_mut()[0];
        for slot in 0..pool.n - 2 {
            assert_eq!(pool.owner[slot], (slot + TOP_K) as i32);
            assert_eq!(pool.stamp[slot], 1);
        }
        exp.release_cpu_arena(false).unwrap();
    }

    #[test]
    fn auto_sleep_and_rearm() {
        let mut exp = prewarm_fixture();
        exp.attn.mode = Mode::Auto;
        let pool = &mut exp.pools.get_mut()[0];
        *pool = LayerPool::new(pool.slot, 64, pool.cpu_base);
        exp.quota_per_layer = 64;
        for e in 0..TOP_K {
            pool.owner[e] = e as i32;
            pool.map[e] = e as i32;
            pool.state[e].store(READY, Release);
        }
        for _ in 0..16 {
            assert_eq!(step(&exp, &IDS, false), 2.);
        }
        assert_eq!(step(&exp, &IDS, false), 1.);
        assert_eq!(exp.attn_prefetch_stats().attn_prefetch_submitted, 0);
        assert_eq!(step(&exp, &[8; TOP_K], false), 1.);
        assert_eq!(step(&exp, &IDS, false), 2.);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn stq_records_are_advised_once_per_activation() {
        use crate::stq::{Format, Sidecar};
        for format in [Format::V1, Format::V2] {
            let mut exp = prewarm_fixture();
            exp.attn.mode = Mode::Auto;
            let (side, fd) = Sidecar::advice_fixture(format);
            exp.stq = side;
            exp.attn.file.set(fd).unwrap();
            let project = |exp: &Qwen4Experts| {
                let input = [1.0; N_EMBD];
                let mut output = vec![f32::NAN; TOP_K * N_EMBD];
                let call = FgExpertCall {
                    kind: FG_EXP_BATCH,
                    il: 0,
                    ith: 0,
                    nth: 1,
                    n_tokens: 1,
                    ids: IDS.as_ptr(),
                    ids_nb1: size_of_val(&IDS),
                    src: input.as_ptr(),
                    src_nb1: size_of_val(&input),
                    src_nb2: size_of_val(&input),
                    dst: output.as_mut_ptr(),
                    dst_nb1: size_of_val(&input),
                    dst_nb2: TOP_K * size_of_val(&input),
                    router: std::ptr::null(),
                };
                // SAFETY: the fixture maps all eight records, with a full
                // input row and eight disjoint expert output rows.
                assert!(unsafe { exp.stq.dispatch(&call) });
                assert!(output.iter().all(|v| v.is_finite()));
                assert!(output.iter().any(|&v| v != 0.));
                output.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            };
            exp.set_stq_decode(true);
            let baseline = project(&exp);
            exp.set_stq_decode(false);
            for activation in 1..=2 {
                exp.set_stq_decode(true);
                assert_eq!(step(&exp, &IDS, false), 2.);
                assert_eq!(project(&exp), baseline);
                for _ in 0..16 {
                    step(&exp, &IDS, false);
                }
                assert_eq!(step(&exp, &IDS, false), 1.);
                let stats = exp.attn_prefetch_stats();
                assert_eq!(stats.attn_prefetch_submitted, 8 * activation);
                assert_eq!(stats.attn_prefetch_hits, 8 * activation);
                exp.set_stq_decode(false);
            }
        }
    }
}
