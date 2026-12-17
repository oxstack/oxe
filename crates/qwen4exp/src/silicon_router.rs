//! Bounded per-model cost table. Register only kernels admitted by the backend's
//! capability, accuracy and memory checks. A recommendation precedes cache lookup.
//! Once bound, lack of a compatible plan means stay on the existing graph.

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Mode {
    Off,
    Strict,
    Auto,
}
impl Mode {
    pub fn from_env() -> Self {
        Self::parse(
            std::env::var("OXE_SILICON_ROUTER")
                .as_deref()
                .unwrap_or_default(),
        )
    }
    fn parse(value: &str) -> Self {
        match value.trim() {
            s if s.eq_ignore_ascii_case("auto") => Self::Auto,
            s if s.eq_ignore_ascii_case("strict") => Self::Strict,
            _ => Self::Off,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Platform {
    Mac,
    Snapdragon,
    AppleLinux,
}
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Unit {
    AppleCpuNeon,
    AppleCpuSme2,
    MetalGpu,
    AppleAne,
    OryonCpu,
    HexagonHmx,
    AdrenoVulkan,
    AppleLinuxCpu,
    BorealisVulkan14,
    AppleLinuxH14Ane,
}
use Unit::*;
impl Unit {
    fn platform(self) -> Platform {
        match self {
            AppleCpuNeon | AppleCpuSme2 | MetalGpu | AppleAne => Platform::Mac,
            OryonCpu | HexagonHmx | AdrenoVulkan => Platform::Snapdragon,
            _ => Platform::AppleLinux,
        }
    }
    fn lane(self) -> u8 {
        match self {
            AppleCpuNeon | AppleCpuSme2 | AppleLinuxCpu | OryonCpu => 0,
            MetalGpu | AdrenoVulkan | BorealisVulkan14 => 1,
            _ => 2,
        }
    }
    fn supports(self, step: Step) -> bool {
        use Stage::*;
        match self {
            AppleCpuSme2 => step.stage == Router && step.width <= 25,
            AppleAne => step.stage == Draft,
            HexagonHmx | AppleLinuxH14Ane => matches!(step.stage, Prefill | BackgroundPrefill),
            AdrenoVulkan => {
                step.stage == Attention
                    && step.context >= crate::vk_qsa::DEFAULT_AUTO_MIN_N_KV as u32
            }
            _ => true,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stage {
    Prefill,
    Verify,
    Draft,
    Router,
    PleGather,
    BackgroundPrefill,
    Attention,
    HostPrep,
}
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Residency {
    Resident,
    Warm,
    Streaming,
}
/// Context is a caller-selected bucket. Use separate profiles for different
/// models, quantizations, graph revisions and host thread configurations.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Step {
    pub stage: Stage,
    pub width: u32,
    pub context: u32,
    pub residency: Residency,
}

/// Equivalence is scoped to an operation. Ordered SME2 is never a certificate
/// for a whole decoder, a different projection or a different reduction.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct StrictDomain(Stage, Unit);
impl StrictDomain {
    fn new(stage: Stage, unit: Unit) -> Self {
        match (stage, unit) {
            (Stage::Router, AppleCpuSme2) => Self(stage, AppleCpuNeon),
            (Stage::BackgroundPrefill, _) => Self(Stage::Prefill, unit),
            _ => Self(stage, unit),
        }
    }
}

/// Append to the existing model, graph, prompt schedule and KV layout key.
/// Bind once per session, including seeded requests. Agent B has its own key.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct Session {
    domains: [StrictDomain; 8],
    layout: u64,
    schedule: u64,
}
impl Session {
    pub fn new(
        prefill: Unit,
        verify: Unit,
        draft: Unit,
        attention: Unit,
        layout: u64,
        schedule: u64,
    ) -> Option<Self> {
        use Stage::*;
        let cpu = match verify.platform() {
            Platform::Mac => AppleCpuNeon,
            Platform::Snapdragon => OryonCpu,
            Platform::AppleLinux => AppleLinuxCpu,
        };
        let units = [prefill, verify, draft, cpu, cpu, prefill, attention, cpu];
        let stages = [
            Prefill,
            Verify,
            Draft,
            Router,
            PleGather,
            BackgroundPrefill,
            Attention,
            HostPrep,
        ];
        if units.iter().zip(stages).any(|(&u, stage)| {
            u.platform() != verify.platform()
                || !u.supports(Step {
                    stage,
                    width: 1,
                    context: u32::MAX,
                    residency: Residency::Resident,
                })
        }) {
            return None;
        }
        Some(Self {
            domains: std::array::from_fn(|i| StrictDomain::new(stages[i], units[i])),
            layout,
            schedule,
        })
    }
    /// Versioned suffix for persisted keys. Keep unit discriminants stable.
    pub fn cache_tag(&self) -> [u8; 25] {
        let mut tag = [0; 25];
        tag[0] = 1;
        for (byte, domain) in tag[1..9].iter_mut().zip(self.domains) {
            *byte = domain.1 as u8
        }
        tag[9..17].copy_from_slice(&self.layout.to_le_bytes());
        tag[17..].copy_from_slice(&self.schedule.to_le_bytes());
        tag
    }
    fn allows(&self, stage: Stage, unit: Unit) -> bool {
        self.domains[stage as usize] == StrictDomain::new(stage, unit)
    }
}

/// Exclusive borrow of a completed, coherent bank. Device owners must fence
/// writes before lending the slices and finish all work before releasing them.
pub struct UnifiedStateView<'a> {
    session: Session,
    gdn: &'a mut [f32],
    kv: &'a mut [u8],
    clean_end: usize,
}
impl<'a> UnifiedStateView<'a> {
    pub fn new(
        session: Session,
        gdn: &'a mut [f32],
        kv: &'a mut [u8],
        end: usize,
        fast_taint_pos: Option<usize>,
    ) -> Option<Self> {
        // GDN cannot be truncated by shortening a KV slice.
        if fast_taint_pos.is_some_and(|p| end > p) || gdn.is_empty() || kv.is_empty() {
            return None;
        }
        Some(Self {
            session,
            gdn,
            kv,
            clean_end: end,
        })
    }
    pub fn handoff(
        &mut self,
        session: Session,
        end: usize,
        plan: &Plan,
    ) -> Option<(&mut [f32], &mut [u8])> {
        (session == self.session
            && plan.session == session
            && end == self.clean_end
            && matches!(plan.step.stage, Stage::Verify | Stage::Prefill)
            && session.allows(plan.step.stage, plan.unit))
        .then_some((self.gdn, self.kv))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Cost {
    pub ms: f64,
    /// Conservative peak shared traffic. Unknown demand forbids overlap.
    pub dram_gbps_demand: Option<f64>,
}
impl Cost {
    fn valid(self) -> bool {
        self.ms.is_finite()
            && self.ms > 0.
            && self
                .dram_gbps_demand
                .is_none_or(|b| b.is_finite() && b > 0.)
    }
}
#[derive(Clone, Copy)]
struct Entry {
    unit: Unit,
    cost: Cost,
}
struct Row {
    step: Step,
    entries: [Option<Entry>; 4],
    last: Option<Unit>,
}
/// Vulkan admission snapshot for the specific kernel being registered.
/// Available bytes must already exclude reservations and other allocations.
#[derive(Clone, Copy)]
pub struct VulkanAdmission {
    pub working_set: u64,
    pub available: u64,
    pub requires_cooperative_matrix: bool,
    pub cooperative_matrix_supported: bool,
}
impl VulkanAdmission {
    fn allowed(self) -> bool {
        self.working_set > 0
            && self.working_set <= self.available
            && (!self.requires_cooperative_matrix || self.cooperative_matrix_supported)
    }
}
pub struct SiliconProfile {
    platform: Platform,
    budget: f64,
    reserved_host_worker: bool,
    rows: Vec<Row>,
}
impl SiliconProfile {
    pub fn new(platform: Platform, sustainable_gbps: f64) -> Self {
        Self {
            platform,
            budget: if sustainable_gbps.is_finite() {
                sustainable_gbps.max(0.)
            } else {
                0.
            },
            reserved_host_worker: false,
            rows: Vec::new(),
        }
    }
    /// The caller has excluded one host worker from the verification team
    /// and measured both jobs with that placement.
    pub fn with_reserved_host_worker(mut self) -> Self {
        self.reserved_host_worker = true;
        self
    }
    fn index(&self, step: Step) -> Result<usize, usize> {
        self.rows.binary_search_by_key(&step, |r| r.step)
    }
    /// Cold path. Borealis requires the device's current available heap and
    /// total working set, including scratch. Cooperative kernels need a
    /// separate positive feature probe before registration.
    pub fn register(
        &mut self,
        step: Step,
        unit: Unit,
        cost: Cost,
        heap: Option<VulkanAdmission>,
    ) -> bool {
        if !cost.valid()
            || step.width == 0
            || unit.platform() != self.platform
            || !unit.supports(step)
            || (unit == BorealisVulkan14 && !heap.is_some_and(VulkanAdmission::allowed))
        {
            return false;
        }
        let idx = match self.index(step) {
            Ok(i) => i,
            Err(i) if self.rows.len() < 256 => {
                self.rows.insert(
                    i,
                    Row {
                        step,
                        entries: [None; 4],
                        last: None,
                    },
                );
                i
            }
            _ => return false,
        };
        for slot in &mut self.rows[idx].entries {
            if slot.is_none_or(|e| e.unit == unit) {
                *slot = Some(Entry { unit, cost });
                return true;
            }
        }
        false
    }
}
#[derive(Debug, Copy, Clone)]
pub struct Plan {
    session: Session,
    step: Step,
    unit: Unit,
    cost: Cost,
}
impl Plan {
    pub fn unit(&self) -> Unit {
        self.unit
    }
    pub fn cost(&self) -> Cost {
        self.cost
    }
}
#[derive(Default, Clone, Copy, Debug)]
pub struct Measurements {
    pub selected: u64,
    pub completed: u64,
    pub predicted_ms: f64,
    pub actual_ms: f64,
}
#[derive(Default)]
pub struct Counters {
    by_stage: [[Measurements; 10]; 8],
    pub predicted_overlap_ms: f64,
    pub contention_throttles: u64,
}
impl Counters {
    pub fn get(&self, stage: Stage, unit: Unit) -> Measurements {
        self.by_stage[stage as usize][unit as usize]
    }
}
pub struct SiliconRouter {
    profile: SiliconProfile,
    mode: Mode,
    pub counters: Counters,
}
impl SiliconRouter {
    pub fn new(profile: SiliconProfile, mode: Mode) -> Self {
        Self {
            profile,
            mode,
            counters: Counters::default(),
        }
    }
    /// Compare qualified backends before binding a session. Never dispatch an
    /// unbound recommendation against live state.
    pub fn recommend(&self, step: Step) -> Option<Unit> {
        self.choose(step, None).map(|(_, p)| p.unit)
    }
    /// Bind the request before probing a prefix. Missing measurements are
    /// explicit fallbacks supplied by the graph owner in the baseline key.
    pub fn bind_session(&self, baseline: Session, steps: &[Step]) -> Option<Session> {
        let mut bound = baseline;
        let mut seen = 0u16;
        for &step in steps {
            let stage = step.stage;
            if !matches!(
                stage,
                Stage::Prefill | Stage::Verify | Stage::Draft | Stage::Attention
            ) || seen & (1 << stage as u8) != 0
            {
                return None;
            }
            seen |= 1 << stage as u8;
            if let Some(unit) = self.recommend(step) {
                if unit.platform() != baseline.domains[stage as usize].1.platform() {
                    return None;
                }
                bound.domains[stage as usize] = StrictDomain::new(stage, unit);
                if stage == Stage::Prefill {
                    bound.domains[Stage::BackgroundPrefill as usize] =
                        StrictDomain::new(stage, unit)
                }
            }
        }
        Some(bound)
    }
    fn choose(&self, step: Step, session: Option<&Session>) -> Option<(usize, Entry)> {
        if self.mode == Mode::Off {
            return None;
        }
        let index = self.profile.index(step).ok()?;
        let row = &self.profile.rows[index];
        let mut best: Option<Entry> = None;
        let mut previous = None;
        for entry in row.entries.iter().flatten().copied() {
            if session.is_some_and(|s| !s.allows(step.stage, entry.unit)) {
                continue;
            }
            if best.is_none_or(|b| entry.cost.ms < b.cost.ms) {
                best = Some(entry)
            }
            if Some(entry.unit) == row.last {
                previous = Some(entry)
            }
        }
        let mut winner = best?;
        if let Some(old) = previous {
            if winner.cost.ms >= old.cost.ms * 0.80 {
                winner = old
            }
        }
        Some((index, winner))
    }
    pub fn plan_step(&mut self, session: &Session, step: Step) -> Option<Plan> {
        let (index, winner) = self.choose(step, Some(session))?;
        let plan = Plan {
            session: *session,
            step,
            unit: winner.unit,
            cost: winner.cost,
        };
        self.profile.rows[index].last = Some(plan.unit);
        self.counters.by_stage[step.stage as usize][plan.unit as usize].selected += 1;
        Some(plan)
    }
    /// Only completed, successful submissions train the latency predictor.
    /// Never smooth a bandwidth spike down into a false admission.
    pub fn observe(&mut self, plan: Plan, actual: Cost) -> bool {
        if !actual.valid() {
            return false;
        }
        let Ok(i) = self.profile.index(plan.step) else {
            return false;
        };
        let Some(entry) = self.profile.rows[i]
            .entries
            .iter_mut()
            .flatten()
            .find(|e| e.unit == plan.unit)
        else {
            return false;
        };
        let old = entry.cost.ms;
        entry.cost.ms = old + (actual.ms.clamp(old * 0.5, old * 1.5) - old) * 0.125;
        entry.cost.dram_gbps_demand = match (entry.cost.dram_gbps_demand, actual.dram_gbps_demand) {
            (Some(a), Some(b)) => Some(a.max(b)),
            _ => None,
        };
        let m = &mut self.counters.by_stage[plan.step.stage as usize][plan.unit as usize];
        m.completed += 1;
        m.predicted_ms += plan.cost.ms;
        m.actual_ms += actual.ms;
        true
    }
    /// One serialized side lane. Admit whole independent jobs in priority order.
    /// Re-read current costs so a bandwidth spike revokes stale permissions.
    pub fn plan_concurrent_overlap(&mut self, foreground: &Plan, jobs: &[Plan]) -> Overlap {
        let mut out = Overlap::default();
        if self.mode == Mode::Off || foreground.step.stage != Stage::Verify {
            return out;
        }
        let Some(fg) = self.current(foreground) else {
            return out;
        };
        for (i, job) in jobs.iter().take(64).enumerate() {
            use Stage::*;
            let separate_host = self.profile.reserved_host_worker
                && job.unit.lane() == 0
                && matches!(job.step.stage, HostPrep | PleGather);
            if !matches!(
                job.step.stage,
                HostPrep | Draft | PleGather | Router | BackgroundPrefill
            ) || (job.step.stage == BackgroundPrefill && self.mode == Mode::Strict)
                || (foreground.unit.lane() == job.unit.lane() && !separate_host)
            {
                continue;
            }
            let Some(bg) = self.current(job) else {
                continue;
            };
            if !matches!((fg.dram_gbps_demand, bg.dram_gbps_demand), (Some(a), Some(b)) if a + b <= self.profile.budget)
            {
                self.counters.contention_throttles += 1;
                continue;
            }
            if out.saved_ms + bg.ms <= fg.ms {
                out.mask |= 1 << i;
                out.saved_ms += bg.ms;
            }
        }
        self.counters.predicted_overlap_ms += out.saved_ms;
        out
    }
    fn current(&self, p: &Plan) -> Option<Cost> {
        self.profile.rows[self.profile.index(p.step).ok()?]
            .entries
            .iter()
            .flatten()
            .find(|e| e.unit == p.unit)
            .map(|e| e.cost)
    }
}
#[derive(Default, Debug)]
pub struct Overlap {
    pub mask: u64,
    pub saved_ms: f64,
}

// A worker miss means the graph thread's speculative copies were wasted.
// Skip that probe after three consecutive misses, then resume immediately
// when the worker sees an all-hit batch. All state lives under the PLE lock.
pub(crate) struct PleRoute {
    router: SiliconRouter,
    session: Session,
    cpu: Unit,
    misses: [u8; 25],
    pending: Option<(Step, Option<Plan>, std::time::Instant)>,
}
impl PleRoute {
    pub(crate) fn from_env() -> Option<Box<Self>> {
        let mode = Mode::from_env();
        if mode == Mode::Off || !cfg!(target_arch = "aarch64") {
            return None;
        }
        let cpu = if cfg!(target_os = "macos") {
            AppleCpuNeon
        } else if sched::is_apple_silicon() {
            AppleLinuxCpu
        } else {
            let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
            if !info
                .lines()
                .filter_map(|s| s.split_once(':'))
                .any(|(k, v)| k.trim() == "CPU implementer" && v.trim() == "0x51")
            {
                return None;
            }
            OryonCpu
        };
        Some(Box::new(Self::new(cpu, mode)))
    }
    fn new(cpu: Unit, mode: Mode) -> Self {
        let mut p = SiliconProfile::new(cpu.platform(), 0.);
        p.rows.reserve_exact(50);
        Self {
            router: SiliconRouter::new(p, mode),
            session: Session::new(cpu, cpu, cpu, cpu, 0, 0).unwrap(),
            cpu,
            misses: [0; 25],
            pending: None,
        }
    }
    pub(crate) fn begin(&mut self, rows: usize) -> bool {
        self.pending = None;
        if !rows.is_multiple_of(16) || !(16..=400).contains(&rows) {
            return true;
        }
        let width = rows / 16;
        let probe = self.misses[width - 1] < 3;
        let step = Step {
            stage: Stage::PleGather,
            width: width as u32,
            context: 0,
            residency: if probe {
                Residency::Warm
            } else {
                Residency::Streaming
            },
        };
        let plan = self.router.plan_step(&self.session, step);
        self.pending = Some((step, plan, std::time::Instant::now()));
        probe
    }
    pub(crate) fn finish(&mut self, hit: bool, failed: bool) {
        let Some((s, plan, start)) = self.pending.take() else {
            return;
        };
        if failed {
            return;
        }
        let misses = &mut self.misses[s.width as usize - 1];
        *misses = if hit { 0 } else { misses.saturating_add(1) };
        let cost = Cost {
            ms: start.elapsed().as_secs_f64() * 1000.,
            dram_gbps_demand: None,
        };
        if let Some(plan) = plan {
            self.router.observe(plan, cost);
        } else {
            self.router.profile.register(s, self.cpu, cost, None);
        }
    }
    pub(crate) fn measurements(&self) -> Measurements {
        self.router.counters.get(Stage::PleGather, self.cpu)
    }
}

// The native graph already owns a packed panel and an exact serial fallback.
// Only worker zero enters here. No pointer crosses the scheduling interface.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
mod live {
    use super::*;
    use std::{cell::RefCell, time::Instant};

    struct Live {
        router: SiliconRouter,
        session: Session,
        samples: [[[f64; 3]; 2]; 25],
        counts: [usize; 25],
        pending: Option<(Step, Option<Plan>, Instant)>,
    }
    impl Live {
        fn new(mode: Mode) -> Self {
            let mut profile = SiliconProfile::new(Platform::Mac, 0.);
            profile.rows.reserve_exact(25);
            Self {
                router: SiliconRouter::new(profile, mode),
                session: Session::new(AppleCpuNeon, AppleCpuNeon, AppleCpuNeon, AppleCpuNeon, 0, 0)
                    .unwrap(),
                samples: [[[0.; 3]; 2]; 25],
                counts: [0; 25],
                pending: None,
            }
        }
        fn begin(&mut self, width: u32) -> bool {
            let i = width as usize - 1;
            let step = Step {
                stage: Stage::Router,
                width,
                context: 0,
                residency: Residency::Resident,
            };
            let plan = self.router.plan_step(&self.session, step);
            let unit = plan.map_or_else(
                || {
                    if self.counts[i].is_multiple_of(2) {
                        AppleCpuSme2
                    } else {
                        AppleCpuNeon
                    }
                },
                |p| p.unit,
            );
            self.pending = Some((step, plan, Instant::now()));
            unit == AppleCpuSme2
        }
        fn finish(&mut self, success: bool, now: Instant) {
            let Some((step, plan, start)) = self.pending.take() else {
                return;
            };
            let ms = now.saturating_duration_since(start).as_secs_f64() * 1000.;
            if !success || ms == 0. {
                return;
            }
            let cost = Cost {
                ms,
                dram_gbps_demand: None,
            };
            if let Some(plan) = plan {
                self.router.observe(plan, cost);
                return;
            }
            let i = step.width as usize - 1;
            let n = self.counts[i];
            self.samples[i][n % 2][n / 2] = ms;
            self.counts[i] += 1;
            if n == 5 {
                for (samples, unit) in self.samples[i].iter_mut().zip([AppleCpuSme2, AppleCpuNeon])
                {
                    samples.sort_unstable_by(f64::total_cmp);
                    self.router.profile.register(
                        step,
                        unit,
                        Cost {
                            ms: samples[1],
                            ..cost
                        },
                        None,
                    );
                }
            }
        }
    }
    thread_local! {
        static LIVE: RefCell<Option<Box<Live>>> = RefCell::new(match Mode::from_env() {
            Mode::Off => None,
            mode => Some(Box::new(Live::new(mode))),
        });
    }
    /// Per-worker projections since calibration, read on the graph owner thread.
    pub fn ordered_measurements(unit: Unit) -> Option<Measurements> {
        LIVE.with_borrow(|live| {
            live.as_ref()
                .map(|l| l.router.counters.get(Stage::Router, unit))
        })
    }
    // 0 = unchanged graph, 1 = timed SME2, 2 = timed NEON.
    #[unsafe(no_mangle)]
    extern "C" fn oxe_silicon_begin(width: u32) -> u32 {
        if !(1..=25).contains(&width) {
            return 0;
        }
        LIVE.with_borrow_mut(|live| match live {
            None => 0,
            Some(l) => {
                if l.begin(width) {
                    1
                } else {
                    2
                }
            }
        })
    }
    #[unsafe(no_mangle)]
    extern "C" fn oxe_silicon_end(success: bool) {
        let now = Instant::now();
        LIVE.with_borrow_mut(|live| {
            if let Some(l) = live {
                l.finish(success, now)
            }
        })
    }
    #[test]
    fn paired_live_calibration() {
        let mut live = Live::new(Mode::Auto);
        for width in 1..=25 {
            for us in [2000, 100, 25, 98, 24, 99] {
                live.begin(width);
                live.finish(
                    true,
                    live.pending.unwrap().2 + std::time::Duration::from_micros(us),
                );
            }
            assert!(live.begin(width));
            live.finish(false, Instant::now());
        }
    }
}

#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
pub use live::ordered_measurements;

#[cfg(test)]
mod tests {
    use super::*;
    use Residency::*;
    use Stage::*;

    fn step(stage: Stage, width: u32, context: u32, residency: Residency) -> Step {
        Step {
            stage,
            width,
            context,
            residency,
        }
    }
    fn cost(ms: f64, gbps: f64) -> Cost {
        Cost {
            ms,
            dram_gbps_demand: Some(gbps),
        }
    }
    fn latency(ms: f64) -> Cost {
        Cost {
            ms,
            dram_gbps_demand: None,
        }
    }
    fn mac(unit: Unit) -> Session {
        Session::new(MetalGpu, unit, AppleCpuNeon, unit, 1, 2).unwrap()
    }
    fn add(p: &mut SiliconProfile, s: Step, u: Unit, c: Cost) {
        assert!(p.register(s, u, c, None))
    }

    #[test]
    fn wave8_and_9_workload_replay() {
        // Compare equal work in ms per generated token, never feed tok/s
        // into the live per-submission model. Widths are scenario labels.
        for (prose, code, cold, warm) in [
            (
                (69.98, 58.42),
                (69.43, 63.26),
                (70.07, 90.28),
                (158.25, 142.97),
            ),
            (
                (70.15, 61.24),
                (70.23, 65.38),
                (73.26, 81.82),
                (142.10, 142.50),
            ),
        ] {
            let mut p = SiliconProfile::new(Platform::Mac, 0.);
            for (s, (cpu, gpu)) in [
                (step(Verify, 2, 44, Resident), prose),
                (step(Verify, 4, 53, Resident), code),
            ]
            .into_iter()
            .chain((8..=25).flat_map(|t| {
                [
                    (step(Verify, t, 985, Resident), cold),
                    (step(Verify, t, 985, Warm), warm),
                ]
            })) {
                add(&mut p, s, AppleCpuNeon, latency(1000. / cpu));
                add(&mut p, s, MetalGpu, latency(1000. / gpu));
            }
            let r = SiliconRouter::new(p, Mode::Auto);
            assert_eq!(
                r.recommend(step(Verify, 2, 44, Resident)),
                Some(AppleCpuNeon)
            );
            assert_eq!(
                r.recommend(step(Verify, 4, 53, Resident)),
                Some(AppleCpuNeon)
            );
            for t in 8..=25 {
                assert_eq!(r.recommend(step(Verify, t, 985, Resident)), Some(MetalGpu));
                assert_eq!(
                    r.recommend(step(Verify, t, 985, Warm)),
                    Some(if warm.0 > warm.1 {
                        AppleCpuNeon
                    } else {
                        MetalGpu
                    })
                );
            }
        }
        // Both control and experimental servers already use eligible Metal prefill.
        for (short, long) in [(631.10, 437.52), (577.44, 442.60)] {
            let mut p = SiliconProfile::new(Platform::Mac, 0.);
            for (t, rate) in [(4096, short), (16384, long)] {
                add(
                    &mut p,
                    step(Prefill, t, 0, Resident),
                    MetalGpu,
                    latency(t as f64 * 1000. / rate),
                );
            }
            let mut r = SiliconRouter::new(p, Mode::Strict);
            for t in [4096, 16384] {
                assert_eq!(
                    r.plan_step(&mac(AppleCpuNeon), step(Prefill, t, 0, Resident))
                        .unwrap()
                        .unit,
                    MetalGpu
                );
            }
        }
    }

    #[test]
    fn strict_state_and_oracle() {
        let s = step(Verify, 8, 985, Resident);
        let mut p = SiliconProfile::new(Platform::Mac, 100.);
        add(&mut p, s, MetalGpu, latency(10.));
        add(&mut p, s, AppleCpuNeon, latency(30.));
        let mut r = SiliconRouter::new(p, Mode::Strict);
        let cpu = mac(AppleCpuNeon);
        let gpu = mac(MetalGpu);
        let bound = r.bind_session(cpu, &[s]).unwrap();
        assert_ne!(bound.cache_tag(), cpu.cache_tag());
        assert_eq!(r.plan_step(&bound, s).unwrap().unit, MetalGpu);
        assert!(r.bind_session(cpu, &[s, s]).is_none());
        let plan = r.plan_step(&cpu, s).unwrap();
        assert_eq!(plan.unit, AppleCpuNeon);
        let (mut gdn, mut kv) = ([0.; 4], [0; 8]);
        let addr = (gdn.as_ptr(), kv.as_ptr());
        assert!(UnifiedStateView::new(cpu, &mut gdn, &mut kv, 985, Some(984)).is_none());
        let mut view = UnifiedStateView::new(cpu, &mut gdn, &mut kv, 985, Some(985)).unwrap();
        for other in [
            gpu,
            Session { layout: 3, ..cpu },
            Session { schedule: 9, ..cpu },
            Session::new(AppleCpuNeon, AppleCpuNeon, AppleCpuNeon, AppleCpuNeon, 1, 2).unwrap(),
        ] {
            assert_ne!(cpu.cache_tag(), other.cache_tag());
            assert!(view
                .handoff(cpu, 985, &r.plan_step(&other, s).unwrap())
                .is_none());
            assert!(view.handoff(other, 985, &plan).is_none());
        }
        assert!(view.handoff(cpu, 984, &plan).is_none());
        let (a, b) = view.handoff(cpu, 985, &plan).unwrap();
        assert_eq!((a.as_ptr(), b.as_ptr()), addr);
    }

    #[test]
    fn hysteresis_and_clipping() {
        let s = step(Router, 4, 0, Resident);
        let mut p = SiliconProfile::new(Platform::Mac, 0.);
        for u in [AppleCpuNeon, AppleCpuSme2] {
            add(&mut p, s, u, latency(1.))
        }
        let mut r = SiliconRouter::new(p, Mode::Auto);
        for i in 0..200 {
            let plan = r.plan_step(&mac(AppleCpuNeon), s).unwrap();
            assert_eq!(plan.unit, AppleCpuNeon);
            assert!(r.observe(plan, latency(if i % 2 == 0 { 1.1 } else { 0.9 })));
        }
        let plan = r.plan_step(&mac(AppleCpuNeon), s).unwrap();
        assert!(!r.observe(plan, latency(f64::NAN)));
        assert!(r.observe(plan, latency(1e9)));
        assert!(r.plan_step(&mac(AppleCpuNeon), s).unwrap().cost.ms < 1.1);
        for _ in 0..20 {
            let p = r.plan_step(&mac(AppleCpuNeon), s).unwrap();
            r.observe(p, latency(2.));
            if p.unit == AppleCpuSme2 {
                return;
            }
        }
        panic!("sustained slowdown should switch units");
    }

    #[test]
    fn snapdragon_replay_and_agent_budget() {
        let mut p = SiliconProfile::new(Platform::Snapdragon, 100.);
        for (t, rate) in [(4096, 351.6), (16384, 310.3)] {
            add(
                &mut p,
                step(Prefill, t, 0, Resident),
                HexagonHmx,
                latency(t as f64 * 1000. / rate),
            );
        }
        // #264 Q3_K_XXS MTP3. Same quant, separate residency.
        for (res, rate) in [(Streaming, 12.14), (Resident, 29.52)] {
            add(
                &mut p,
                step(Verify, 4, 44, res),
                OryonCpu,
                latency(1000. / rate),
            );
        }
        let a = Session::new(HexagonHmx, OryonCpu, OryonCpu, OryonCpu, 0, 0).unwrap();
        let fg = step(Verify, 1, 4096, Resident);
        let bg = step(BackgroundPrefill, 16, 0, Resident);
        add(&mut p, fg, OryonCpu, cost(30., 70.));
        add(&mut p, bg, HexagonHmx, cost(22., 30.));
        let mut r = SiliconRouter::new(p, Mode::Auto);
        for t in [4096, 16384] {
            assert_eq!(r.recommend(step(Prefill, t, 0, Resident)), Some(HexagonHmx))
        }
        let mut decode = |res| r.plan_step(&a, step(Verify, 4, 44, res)).unwrap();
        assert!(decode(Streaming).cost.ms > 2. * decode(Resident).cost.ms);
        let x = r.plan_step(&a, fg).unwrap();
        let y = r.plan_step(&a, bg).unwrap();
        assert_eq!(r.plan_concurrent_overlap(&x, &[y]).saved_ms, 22.);
        r.mode = Mode::Strict;
        assert_eq!(r.plan_concurrent_overlap(&x, &[y]).mask, 0);
        r.mode = Mode::Auto;
        r.observe(y, cost(22., 30.01));
        assert_eq!(r.plan_concurrent_overlap(&x, &[y]).mask, 0);
        assert_eq!(r.counters.contention_throttles, 1);
        assert_eq!(r.counters.get(BackgroundPrefill, HexagonHmx).actual_ms, 22.);
    }

    #[test]
    fn reserved_host_prep_and_modes() {
        for (value, expected) in [
            ("  AUTO ", Mode::Auto),
            ("Strict", Mode::Strict),
            ("off", Mode::Off),
            ("", Mode::Off),
            ("invalid", Mode::Off),
        ] {
            assert_eq!(Mode::parse(value), expected);
        }
        let mut p = SiliconProfile::new(Platform::Snapdragon, 100.);
        let verify = step(Verify, 1, 256, Resident);
        let prep = step(HostPrep, 1, 256, Resident);
        add(&mut p, verify, OryonCpu, cost(25., 90.));
        add(&mut p, prep, OryonCpu, cost(0.5, 5.));
        let a = Session::new(OryonCpu, OryonCpu, OryonCpu, OryonCpu, 1, 1).unwrap();
        let mut r = SiliconRouter::new(p, Mode::Strict);
        let x = r.plan_step(&a, verify).unwrap();
        let y = r.plan_step(&a, prep).unwrap();
        assert_eq!(r.plan_concurrent_overlap(&x, &[y]).mask, 0);
        let mut reserved = SiliconRouter::new(r.profile.with_reserved_host_worker(), Mode::Strict);
        assert_eq!(reserved.plan_concurrent_overlap(&x, &[y]).mask, 1);
        reserved.observe(x, cost(25., 96.));
        assert_eq!(reserved.plan_concurrent_overlap(&x, &[y]).mask, 0);
    }
    #[test]
    fn capability_and_table_limits() {
        let mut p = SiliconProfile::new(Platform::Snapdragon, 100.);
        let threshold = crate::vk_qsa::DEFAULT_AUTO_MIN_N_KV as u32;
        let short = step(Attention, 256, threshold - 1, Resident);
        let long = step(Attention, 256, threshold, Resident);
        assert!(!p.register(short, AdrenoVulkan, latency(1.), None));
        add(&mut p, long, AdrenoVulkan, latency(1.));
        assert!(!p.register(long, HexagonHmx, latency(1.), None));
        assert!(!p.register(long, OryonCpu, cost(1., f64::NAN), None));
        for t in 1..=255 {
            add(&mut p, step(Verify, t, 0, Resident), OryonCpu, latency(1.))
        }
        assert!(!p.register(short, OryonCpu, latency(1.), None));
        let mut p = SiliconProfile::new(Platform::Mac, 0.);
        let s = step(Draft, 1, 0, Resident);
        add(&mut p, s, AppleAne, latency(1.));
        assert!(!p.register(step(Verify, 1, 0, Resident), AppleAne, latency(1.), None));
        assert!(Session::new(AppleCpuNeon, AppleCpuSme2, AppleAne, AppleCpuNeon, 0, 0).is_none());
        assert!(Session::new(
            AppleLinuxH14Ane,
            AppleLinuxCpu,
            AppleLinuxCpu,
            AppleLinuxCpu,
            0,
            0
        )
        .is_some());
    }

    #[test]
    fn async_ple_recovery() {
        for u in [AppleCpuNeon, OryonCpu, AppleLinuxCpu] {
            let mut route = PleRoute::new(u, Mode::Auto);
            for _ in 0..3 {
                assert!(route.begin(64));
                route.finish(false, false)
            }
            assert!(route.begin(16));
            route.finish(true, false);
            assert!(!route.begin(64));
            route.finish(true, true);
            assert!(!route.begin(64));
            route.finish(true, false);
            assert!(route.begin(64));
            assert!(route.begin(usize::MAX));
        }
    }
    #[test]
    fn metal_window() {
        let mut p = SiliconProfile::new(Platform::Mac, 180.);
        let fg = step(Verify, 2, 44, Resident);
        add(&mut p, fg, MetalGpu, cost(25.06, 150.));
        let jobs = [Draft, HostPrep, PleGather, Router].map(|stage| step(stage, 2, 44, Resident));
        for (s, ms) in jobs.into_iter().zip([1.710, 14., 1.967, 8.]) {
            add(&mut p, s, AppleCpuNeon, cost(ms, 20.))
        }
        let mut r = SiliconRouter::new(p, Mode::Auto);
        let mut plan = |s| r.plan_step(&mac(MetalGpu), s).unwrap();
        let x = plan(fg);
        let y = jobs.map(plan);
        assert_eq!(r.plan_concurrent_overlap(&x, &y).mask, 7);
        r.observe(x, latency(25.06));
        assert_eq!(r.plan_concurrent_overlap(&x, &y).mask, 0);
    }

    #[test]
    fn m2_heap_and_attention() {
        let heap = 8_201_961_472;
        let arena = VulkanAdmission {
            working_set: 8 << 20,
            available: heap,
            requires_cooperative_matrix: false,
            cooperative_matrix_supported: false,
        };
        let mut p = SiliconProfile::new(Platform::AppleLinux, 0.);
        for (t, cpu, gpu) in [(1, 0.62, 175.6), (4, 2., 211.), (8, 3.75, 196.6)] {
            let s = step(Attention, t, 0, Resident);
            assert!(!p.register(
                s,
                BorealisVulkan14,
                latency(1.),
                Some(VulkanAdmission {
                    working_set: heap + 1,
                    ..arena
                })
            ));
            assert!(!p.register(
                s,
                BorealisVulkan14,
                latency(1.),
                Some(VulkanAdmission {
                    requires_cooperative_matrix: true,
                    ..arena
                })
            ));
            assert!(p.register(s, BorealisVulkan14, latency(gpu / 1000.), Some(arena)));
            add(&mut p, s, AppleLinuxCpu, latency(cpu / 1000.));
        }
        let s = step(Verify, 4, 0, Resident);
        add(&mut p, s, AppleLinuxCpu, cost(0.029208, 87.79)); // #260 isolated Q2_K
        assert!(!p.register(s, AppleLinuxH14Ane, latency(1.), None));
        assert!(!p.register(s, MetalGpu, latency(1.), None));
        let mut r = SiliconRouter::new(p, Mode::Auto);
        for t in [1, 4, 8] {
            assert_eq!(
                r.recommend(step(Attention, t, 0, Resident)),
                Some(AppleLinuxCpu)
            )
        }
        assert_eq!(r.recommend(s), Some(AppleLinuxCpu));
        r.mode = Mode::Off;
        assert_eq!(r.recommend(s), None);
    }
    #[test]
    #[ignore = "run optimized, wall-clock measurement"]
    fn planner_latency() {
        use std::hint::black_box;
        let mut p = SiliconProfile::new(Platform::Mac, 0.);
        for i in 0..256 {
            let s = step(Router, 8, i, Resident);
            add(&mut p, s, AppleCpuNeon, latency(0.09654));
            add(&mut p, s, AppleCpuSme2, latency(0.02092));
        }
        let mut r = SiliconRouter::new(p, Mode::Strict);
        let start = std::time::Instant::now();
        for i in 0..1_000_000 {
            black_box(
                r.plan_step(
                    &mac(AppleCpuNeon),
                    black_box(step(Router, 8, i % 256, Resident)),
                )
                .unwrap(),
            );
        }
        eprintln!("{} ns/plan", start.elapsed().as_nanos() / 1_000_000);
    }
}
