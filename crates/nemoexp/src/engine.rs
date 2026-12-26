mod reload;
pub use reload::ReloadableNemo;
mod cohort;
mod depth;
mod hypic;
mod logits;
pub(crate) mod overlap;
#[cfg(feature = "vdraft")]
pub(crate) mod vtcm;
#[path = "xray.rs"]
pub mod xray;
#[cfg(feature = "npu-prefill")]
use crate::vdraft_train::{online, Edge};
use logits::{draft_winner, finite_logits, winner};

pub(crate) fn finite_row(row: &[f32]) -> bool {
    finite_logits(row)
}

pub(crate) fn winner_row(row: &[f32]) -> u32 {
    winner(row)
}

#[cfg(all(test, target_os = "macos"))]
pub(crate) fn head_winners(rows: &[crate::Row]) -> Vec<u32> {
    rows.iter().map(|r| winner(r)).collect()
}
use overlap::Mode;
mod shortlist;
use shortlist::AdaptiveDraftShortlist;
mod state;
use super::{
    cache::Cache,
    graph::{replay, Gdp, Graph, Journal, TrunkMode},
    weights::{self, Plan},
    Batch, Result, Row, Shape, NANO,
};
pub use state::PrefixStore;
use std::{
    path::Path,
    sync::{Arc, Mutex},
};
use weights::{CHUNK, RESERVE};

pub fn prefill_batch() -> usize {
    std::env::var("OXE_NEMO_PREFILL_BATCH")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(256)
        .clamp(8, crate::graph::MAX_PREFILL_BATCH)
}

/// Shared weights and one LFU arena. Lock before entering Rayon so a
/// nested parallel job cannot block a worker on its own cache.
pub struct NemoShared {
    pub(crate) rendezvous: bool,
    hybrid: bool,
    kv_mode: weights::KvMode,
    screen: Option<Mutex<crate::mtp_screen::Screen>>,
    #[cfg(feature = "npu-prefill")]
    drafter: Option<vtcm::Drafter>,
    pub(crate) expert_overlap: Mode,
    spin: Option<Arc<rayon::ThreadPool>>,
    pub(crate) plan: Plan,
    pool: Arc<rayon::ThreadPool>,
    prefill_pool: Option<Arc<rayon::ThreadPool>>,
    shape: Shape,
    mtp_enabled: bool,
    mtp_max: usize,
    draft_vocab: usize,
    prefix_enabled: bool,
    ctx: usize,
    grow: bool,
    batch: usize,
    arena: Mutex<Arena>,
    available: fn() -> Option<u64>,
    #[cfg(feature = "npu-prefill")]
    pub(crate) hmx: Option<crate::hmx::Slot>,
}
impl NemoShared {
    #[cfg(feature = "npu-prefill")]
    fn online(&self) -> Option<&online::Online> {
        self.drafter.as_ref()?.online()
    }

    // Only plain single-row decode may enter the coordinator thread whose
    // thread-local sched team intercepts short projections.
    fn decode_pool(&self, rows: usize) -> &rayon::ThreadPool {
        if rows == 1 {
            if let Some(spin) = &self.spin {
                return spin;
            }
        }
        self.verify_pool(rows)
    }

    // Verification never uses the single-row spin coordinator.
    fn verify_pool(&self, rows: usize) -> &rayon::ThreadPool {
        if rows >= 4 {
            self.wide_pool()
        } else {
            &self.pool
        }
    }

    fn wide_pool(&self) -> &rayon::ThreadPool {
        self.prefill_pool.as_deref().unwrap_or(&self.pool)
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Arena>> {
        self.arena.lock().map_err(|_| "Nano cache poisoned".into())
    }
    /// Conservative admission check before removing a request from the
    /// queue. The arena still charges the actual allocation under its lock.
    pub fn session_fits(&self, history: u64) -> bool {
        let bytes = SESSION
            + weights::initial(self.ctx, self.grow) as u64 * weights::kv_budget_mode(self.kv_mode);
        (self.available)().is_some_and(|free| free.saturating_sub(RESERVE + bytes) >= history)
            && self
                .lock()
                .is_ok_and(|a| a.budget.saturating_sub(a.charged) >= bytes + 80 * SLOT)
    }
    /// Start an empty sequence without loading another copy of the model.
    pub fn new_session(self: &Arc<Self>) -> Result<NemoSession> {
        let mut arena = self.lock()?;
        let bytes = SESSION
            + weights::initial(self.ctx, self.grow) as u64 * weights::kv_budget_mode(self.kv_mode);
        arena.charge(bytes, self.available)?;
        let result = NemoSession::empty(self.clone());
        if result.is_err() {
            arena.release(bytes, self.available);
        }
        result
    }
}
struct Arena {
    prefill_scratch: crate::graph::GdpScratch,
    cache: Cache,
    budget: u64,
    charged: u64,
    oracle_charged: u64,
}
pub const MAX_VERIFY_ROWS: usize = 128;
const INITIAL_DEPTH: usize = 3;
pub(crate) const SLOT: u64 = (NANO.latent * NANO.hidden / 32 * 34) as u64;
// Two GDP banks, the rollback journal, logits and warmup queue.
const SESSION: u64 = 128 << 20;
// 16 additional positions: 32 MiB for flat and transposed full-vocab
// logits, up to 42 MiB of GDP deltas, plus projection and route scratch.
const WIDE_SESSION: u64 = 96 << 20;

fn prefix_bytes(s: Shape) -> u64 {
    let (state, conv) = state::gdp_lengths(s);
    (32 * (state + conv) * size_of::<f32>() + 40 * size_of::<Gdp>()) as u64
}

impl Arena {
    fn release(&mut self, bytes: u64, available: fn() -> Option<u64>) {
        self.charged -= bytes;
        let limit = (self.budget - self.charged) / SLOT;
        if limit > self.cache.capacity() as u64 {
            if let Some(live) = available() {
                let spare = live.saturating_sub(RESERVE + self.cache.uncommitted_bytes());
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
        let deficit = (needed + self.cache.uncommitted_bytes()).saturating_sub(free);
        let target = (remaining / SLOT)
            .min((self.cache.capacity() as u64).saturating_sub(deficit.div_ceil(SLOT)));
        self.cache.shrink(target as usize)?;
        if live()? < needed + self.cache.uncommitted_bytes() {
            return Err("insufficient MemAvailable for Nano session or KV growth".into());
        }
        self.charged += bytes;
        Ok(())
    }
    pub(crate) fn configure_oracle(
        &mut self,
        mode: Mode,
        horizon: usize,
        blocks: &[(crate::descriptor::Block, crate::weights::Weights)],
        available: fn() -> Option<u64>,
    ) -> Result<()> {
        if self.oracle_charged > 0 {
            self.cache.disable_oracle();
            let old = std::mem::take(&mut self.oracle_charged);
            self.release(old, available);
        }
        if mode == Mode::Off {
            self.cache.disable_oracle();
            return Ok(());
        }
        let n_moe = blocks
            .iter()
            .take(40)
            .filter(|(_, w)| w.expert_count() != 0)
            .count();
        let with_worker = self.cache.stq.is_none();
        let shape = self.cache.shape();
        let candidates: &[usize] = if with_worker { &[16, 8, 4, 2, 1] } else { &[0] };
        let mut last_err = None;
        for &cap in candidates {
            let max_ready = if with_worker {
                cap.min(self.cache.capacity().max(1))
            } else {
                0
            };
            let bytes =
                crate::oracle::reserved_bytes(shape, n_moe, horizon, max_ready, with_worker);
            match self.charge(bytes, available) {
                Ok(()) => {
                    match self
                        .cache
                        .configure_oracle_with_ready(mode, horizon, blocks, max_ready)
                    {
                        Ok(()) => {
                            self.oracle_charged = bytes;
                            return Ok(());
                        }
                        Err(e) => {
                            self.release(bytes, available);
                            return Err(e);
                        }
                    }
                }
                Err(e) => last_err = Some(e),
            }
        }
        if let Some(err) = last_err {
            eprintln!("Nano oracle prefetch disabled (insufficient headroom): {err}");
        }
        Ok(())
    }
}
pub type Engine = NemoSession;

pub struct Snapshot {
    kv_mode: weights::KvMode,
    depth: usize,
    fingerprint: [u8; 32],
    gdp: Vec<Gdp>,
    tokens: Vec<u32>,
    last: Row,
    last_mtp: Row,
}
// Snapshot clones allocate exactly the initialized rows, without KV.
fn point_bytes(bank: &[Gdp], tokens: &[u32], last: &[f32], last_mtp: &[f32]) -> usize {
    size_of::<Snapshot>()
        + size_of_val(bank)
        + size_of_val(tokens)
        + size_of_val(last)
        + size_of_val(last_mtp)
        + bank
            .iter()
            .map(|g| size_of_val(g.conv.as_slice()) + size_of_val(g.state.as_slice()))
            .sum::<usize>()
}
impl Snapshot {
    pub fn bytes(&self) -> usize {
        point_bytes(&self.gdp, &self.tokens, &self.last, &self.last_mtp)
    }
    pub fn cooldown(&self) -> bool {
        self.depth == 0
    }
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}
struct Window {
    rejection: Option<(u32, u32)>,
    base: usize,
    journal: Journal,
    hidden: crate::graph::TrunkRows,
    previous: Row,
    previous_mtp: Row,
}
pub(crate) struct Pools {
    spin: Option<Arc<rayon::ThreadPool>>,
    decode: Arc<rayon::ThreadPool>,
    prefill: Option<Arc<rayon::ThreadPool>>,
}
fn default_decode_threads(wide: usize, pinned: bool) -> usize {
    if !pinned && wide > 8 {
        wide - 2
    } else {
        wide
    }
}

fn quiet_width(wide: usize, explicit: bool) -> usize {
    match (wide, explicit) {
        (18, false) => 12,
        (10 | 12, false) => 8,
        (8, false) => 6,
        _ => wide,
    }
}

#[test]
fn quiet_decode_and_prefill_share_the_benchmarked_width() {
    for (online, width) in [(18, 12), (12, 8), (8, 6)] {
        assert_eq!(quiet_width(online, false), width);
        assert_eq!(quiet_width(online, true), online);
    }
}

// The common quiet selector covers homogeneous X1 hosts. X2 may expose
// distinct Prime and efficiency classes. Only trust a complete capacity set.
fn prime_team(width: usize, mut cpus: Vec<(usize, Option<u32>)>) -> Vec<usize> {
    if cpus.iter().all(|(_, v)| v.is_some_and(|v| v > 0)) {
        let max = cpus.iter().filter_map(|(_, v)| *v).max();
        cpus.retain(|(_, v)| *v == max);
    }
    cpus.into_iter()
        .map(|(id, _)| id)
        .filter(|&id| id != 0)
        .take(width)
        .collect()
}
fn quiet_team(wide: usize, explicit: bool) -> Option<Vec<usize>> {
    let width = quiet_width(wide, explicit);
    if explicit || wide != 18 || !cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        return sched::placement::quiet_decode_team(width);
    }
    if matches!(
        std::env::var("OXE_CPU_AVOID_IRQ0").as_deref(),
        Ok("off" | "0")
    ) || std::env::var("OXE_ALLOW_CPU0").as_deref() == Ok("1")
    {
        return None;
    }
    let allowed = sched::online_allowed_cpus();
    if allowed.len() != wide {
        return None;
    }
    let data =
        sched::placement::read_cpu_tree(std::path::Path::new("/sys/devices/system/cpu")).ok()?;
    let cpus: Vec<_> = data
        .into_iter()
        .filter(|c| c.online && allowed.contains(&c.id))
        .map(|c| (c.id, c.capacity))
        .collect();
    if cpus.len() != wide {
        return None;
    }
    let team = prime_team(width, cpus);
    (!team.is_empty()).then_some(team)
}
#[test]
fn prime_selection_uses_capacity_and_skips_irq() {
    let mut data: Vec<_> = (0..18)
        .map(|i| (i, Some(if i % 3 == 0 { 512 } else { 1024 })))
        .collect();
    assert_eq!(
        prime_team(12, data.clone()),
        (1..18).filter(|i| i % 3 != 0).collect::<Vec<_>>()
    );
    data[0].1 = None;
    assert_eq!(prime_team(12, data), (1..=12).collect::<Vec<_>>());
}

// A decode-only override must neither replace the 18-core prefill team
// nor be truncated to the number of available Prime cores. Drop automatic
// placement if the requested pool would not fit.
fn pool_widths(wide: usize, decode: usize, explicit: bool, quiet: Option<usize>) -> (usize, usize) {
    match quiet {
        Some(n) if !explicit => (n, n),
        Some(n) if decode <= n => (n, decode),
        _ => (wide, decode),
    }
}

#[test]
fn prime_decode_override_preserves_explicit_width() {
    assert_eq!(pool_widths(18, 16, false, Some(12)), (12, 12));
    assert_eq!(pool_widths(18, 8, true, Some(12)), (12, 8));
    assert_eq!(pool_widths(18, 12, true, Some(12)), (12, 12));
    assert_eq!(pool_widths(18, 18, true, Some(12)), (18, 18));
    assert_eq!(pool_widths(18, 12, true, Some(11)), (18, 12));
    assert_eq!(pool_widths(18, 18, true, None), (18, 18));
}

fn pool(cpus: &[usize]) -> Result<Pools> {
    let threads = std::env::var("OXE_NEMO_THREADS");
    let pinned = threads.is_ok();
    let n = match threads {
        Ok(v) => v
            .parse()
            .ok()
            .filter(|n| (1..=64).contains(n))
            .ok_or("expected OXE_NEMO_THREADS=1..64")?,
        Err(_) => std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(64),
    };
    let wide = if cpus.is_empty() { n } else { cpus.len() };
    #[cfg(target_os = "linux")]
    let cores = crate::affinity::Mask::decode_cores()?;
    #[cfg(not(target_os = "linux"))]
    let cores: Option<Vec<usize>> = None;
    let decode_setting = std::env::var("OXE_NEMO_DECODE_THREADS");
    let explicit_decode = decode_setting.is_ok();
    let decode = match decode_setting {
        Ok(v) => v
            .parse()
            .ok()
            .filter(|n| (1..=wide.min(64)).contains(n))
            .ok_or("expected OXE_NEMO_DECODE_THREADS within compute pool size (1..64)")?,
        Err(std::env::VarError::NotPresent) => cores.as_ref().map_or_else(
            || default_decode_threads(wide, pinned || !cpus.is_empty()),
            Vec::len,
        ),
        Err(e) => return Err(format!("OXE_NEMO_DECODE_THREADS: {e}")),
    };
    if let Some(list) = &cores {
        if list.len() != decode
            || decode > wide.min(64)
            || (!cpus.is_empty() && list.iter().any(|i| !cpus.contains(i)))
        {
            return Err(
                "OXE_NEMO_DECODE_CORES must select one compute CPU per decode worker (1..64)"
                    .into(),
            );
        }
    }
    // A CPU list fixes placement. A thread count fixes width only.
    let automatic = cpus.is_empty() && cores.is_none();
    let quiet = if automatic
        && !pinned
        && !explicit_decode
        && matches!(wide, 8 | 10 | 12)
        && sched::is_snapdragon()
    {
        sched::placement::quiet_profile_team()
    } else if automatic {
        quiet_team(wide, pinned || (explicit_decode && wide != 18))
    } else {
        None
    };
    // Four or more verify rows use the wide pool too.
    let desired = quiet_width(wide, pinned || explicit_decode);
    let (wide, decode) = pool_widths(wide, decode, explicit_decode, quiet.as_ref().map(Vec::len));
    let decode = if automatic && !pinned && !explicit_decode && quiet.is_some() {
        decode.min(desired)
    } else {
        decode
    };
    let quiet = quiet.filter(|team| team.len() == wide);
    let cpus = quiet.as_deref().unwrap_or(cpus);
    let quiet_decode = if automatic && cpus.is_empty() && explicit_decode {
        sched::placement::quiet_decode_team(decode)
    } else {
        None
    };
    let decode_cpus = cores.as_deref().or(quiet_decode.as_deref()).unwrap_or(cpus);
    let spin = match std::env::var("OXE_NEMO_SPIN_POOL") {
        Ok(value) => value == "1",
        Err(std::env::VarError::NotPresent) => {
            cfg!(target_arch = "aarch64")
                && ((!pinned && quiet.is_some()) || quiet_decode.is_some())
        }
        Err(_) => false,
    } && decode > 1
        && decode <= 64;
    let allowed = sched::online_allowed_cpus();
    let placement = if decode_cpus.is_empty() {
        &allowed[..]
    } else {
        decode_cpus
    };
    let spin = spin && placement.len() >= decode;
    if spin
        && placement[..decode]
            .iter()
            .enumerate()
            .any(|(i, cpu)| !allowed.contains(cpu) || placement[..i].contains(cpu))
    {
        return Err("Nano spin workers require distinct allowed CPUs".into());
    }
    let coordinator = if spin {
        let coordinator = compute_pool(&[], 1)?;
        coordinator.install(|| crate::dispatch::start(&placement[..decode]))?;
        Some(coordinator)
    } else {
        None
    };
    // With a sched coordinator the prefill Rayon pool can also service
    // verification and loaders. Keep explicit decode placement independent.
    if spin && automatic && !explicit_decode {
        return Ok(Pools {
            spin: coordinator,
            decode: compute_pool(cpus, wide)?,
            prefill: None,
        });
    }
    Ok(Pools {
        spin: coordinator,
        decode: compute_pool(decode_cpus, decode)?,
        prefill: (cores.is_some() || decode != wide)
            .then(|| compute_pool(cpus, wide))
            .transpose()?,
    })
}
fn compute_pool(cpus: &[usize], n: usize) -> Result<Arc<rayon::ThreadPool>> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(|i| format!("nano-cpu-{i}"))
        .build()
        .map_err(|e| e.to_string())?;
    if !cpus.is_empty() {
        for result in pool.broadcast(|ctx| sched::pin_current_thread(cpus[ctx.index()])) {
            result.map_err(|e| format!("Nano worker placement: {e}"))?;
        }
    }
    Ok(Arc::new(pool))
}
/// One independent sequence, including tentative MTP and replay state.
pub struct NemoSession {
    cycle_copy: bool,
    #[cfg(feature = "npu-prefill")]
    draft_id: Arc<()>,
    #[cfg(test)]
    trace: Option<Batch>,
    route_path: Option<std::path::PathBuf>,
    route_pass: u64,
    warm_worker: Option<std::thread::JoinHandle<()>>,
    cohort: bool,
    reserved: usize,
    wide_charge: u64,
    graph: Graph,
    last_layer_tail: bool,
    ctx: usize,
    tokens: Vec<u32>,
    last: Row,
    last_mtp: Row,
    bank: Vec<Gdp>,
    scratch: Vec<Gdp>,
    #[cfg(feature = "npu-prefill")]
    prior_hidden: Vec<f32>,
    #[cfg(feature = "npu-prefill")]
    pending_edges: Option<Box<[Edge]>>,
    window: Option<Window>,
    draft_vocab: usize,
    adaptive: Option<AdaptiveDraftShortlist>,
    early_drop: bool,
    draft_conf: Option<f32>,
    logits: weights::Buffers,
    draft_logits: weights::Buffers,
    depth: usize,
    control: depth::Controller,
    counts: (u64, u64),
}
fn confident(chain: &mut f32, mass: f32, threshold: f32) -> bool {
    *chain *= 1. / mass;
    mass <= 5. && *chain >= threshold
}

#[test]
fn cumulative_gate_and_legacy_floor() {
    let mut chain = 1.;
    assert!(confident(&mut chain, 2., 0.4));
    assert!(!confident(&mut chain, 2., 0.4));
    assert!(confident(&mut chain, 5., 0.));
    assert!(!confident(&mut chain, 5.01, 0.));
    assert!(confident(&mut 1., 2.5, 0.4));
}

struct DraftProposal {
    tokens: Vec<u32>,
    mtp: usize,
    attempts: usize,
    episodic: bool,
    confidence: [f64; 7],
    verify_start: std::time::Instant,
}

fn draft_vocab(s: Shape) -> Result<usize> {
    Ok(match std::env::var("OXE_NEMO_DRAFT_VOCAB").as_deref() {
        Ok(v) => match v
            .parse::<usize>()
            .map_err(|_| "invalid OXE_NEMO_DRAFT_VOCAB")?
        {
            0 => s.vocab,
            n => n.min(s.vocab),
        },
        Err(std::env::VarError::NotPresent) => 32768.min(s.vocab),
        Err(_) => return Err("invalid OXE_NEMO_DRAFT_VOCAB".into()),
    })
}

fn load_local_plan(
    path: &Path,
    ctx: usize,
    available: u64,
    grow: bool,
    max_depth: usize,
    stq: bool,
) -> Result<(Plan, usize, u64)> {
    let mask = if std::env::var("OXE_NEMO_LATIN_VOCAB_ONLY").as_deref() == Ok("1") {
        let tokenizer = tokenizer::Tokenizer::from_gguf(path).map_err(|e| e.to_string())?;
        if tokenizer.n_vocab() != NANO.vocab {
            return Err("wrong Nano tokenizer size".into());
        }
        let map = crate::vocab_mask::CompactVocab::new(&crate::vocab_mask::classes(&tokenizer))?;
        if max_depth > 0 && map.prefix(draft_vocab(NANO)?).is_empty() {
            return Err("empty Nano draft vocabulary".into());
        }
        Some(map)
    } else {
        None
    };
    let oracle_mode = crate::oracle::parse_mode(std::env::var("OXE_NEMO_ORACLE_PREFETCH"))?;
    let oracle_horizon = crate::oracle::parse_horizon(std::env::var("OXE_NEMO_ORACLE_HORIZON"))?;
    let oracle_reserve = if oracle_mode == Mode::Off {
        0
    } else {
        crate::oracle::reserved_bytes(
            NANO,
            40,
            oracle_horizon,
            crate::oracle::MAX_READY_SLOTS,
            !stq,
        )
    };
    // Reserve remap/scatter and oracle speculative buffers before sizing LFU slots.
    let available = available
        .min(crate::slru_pool::ENGINE_BYTES)
        .saturating_sub(if mask.is_some() { 4 << 20 } else { 0 })
        .saturating_sub(oracle_reserve);
    #[cfg(target_os = "macos")]
    let available = if stq || !crate::metal::enabled() {
        available
    } else {
        available.saturating_sub(crate::metal::spectral::reserve())
    };
    let (plan, slots) = weights::load(path, ctx, available, grow, mask, stq)?;
    Ok((plan, slots, oracle_reserve))
}

fn attn_prefetch_mode(value: std::result::Result<String, std::env::VarError>) -> Result<Mode> {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("" | "off") => Ok(Mode::Off),
        Ok("auto") => Ok(Mode::Auto),
        Ok("on") => Ok(Mode::On),
        _ => Err("expected OXE_NEMO_ATTN_PREFETCH=auto, on or off".into()),
    }
}

#[test]
fn attn_prefetch_defaults_off() {
    assert!(attn_prefetch_mode(Err(std::env::VarError::NotPresent)).unwrap() == Mode::Off);
    for (value, expected) in [
        ("", Mode::Off),
        ("off", Mode::Off),
        ("auto", Mode::Auto),
        ("on", Mode::On),
    ] {
        assert!(
            attn_prefetch_mode(Ok(value.into())).unwrap() == expected,
            "{value:?}"
        );
    }
    assert!(attn_prefetch_mode(Ok("invalid".into())).is_err());
}

// Look only at committed history. Require two consecutive copies and
// agreement with the already verified anchor before proposing a third.
fn cycle_proposal(history: &[u32], anchor: u32, limit: usize) -> Option<Vec<u32>> {
    if limit < 7 {
        return None;
    }
    for width in 1..=12.min(history.len() / 2) {
        let (prev, cycle) = history[history.len() - 2 * width..].split_at(width);
        if cycle[0] == anchor && prev == cycle {
            return Some(
                cycle
                    .iter()
                    .copied()
                    .cycle()
                    .skip(1)
                    .take(limit.min(11))
                    .collect(),
            );
        }
    }
    None
}

#[test]
fn cycle_copy_needs_two_committed_repeats_and_matching_anchor() {
    assert_eq!(
        cycle_proposal(&[8, 1, 2, 1, 2], 1, 7),
        Some(vec![2, 1, 2, 1, 2, 1, 2])
    );
    assert_eq!(cycle_proposal(&[1, 2, 1, 2], 2, 11), None);
    assert_eq!(cycle_proposal(&[2, 1, 2], 1, 11), None);
    assert_eq!(cycle_proposal(&[1, 1], 1, 99), Some(vec![1; 11]));
    assert_eq!(cycle_proposal(&[1, 1], 1, 0), None);
}

impl NemoSession {
    /// Optional periodic continuation. Every proposed ID must still
    /// pass the normal target verifier and its rollback checks.
    pub fn cycle_draft(&self, anchor: u32, limit: usize) -> Option<Vec<u32>> {
        if !self.cycle_copy || self.graph.shared.plan.fleet {
            return None;
        }
        cycle_proposal(&self.tokens, anchor, limit)
    }

    pub fn open(path: &Path, ctx: usize, available: u64) -> Result<Self> {
        Self::open_with_memory(path, ctx, available, false, 7, system_available)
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
        Self::open_with_cpus(path, ctx, available, grow, max_depth, probe, &[])
    }
    pub fn open_with_cpus(
        path: &Path,
        ctx: usize,
        available: u64,
        grow: bool,
        max_depth: usize,
        probe: fn() -> Option<u64>,
        cpus: &[usize],
    ) -> Result<Self> {
        let pool = pool(cpus)?;
        let (plan, slots, oracle_reserve) = pool
            .prefill
            .as_ref()
            .unwrap_or(&pool.decode)
            .install(|| load_local_plan(path, ctx, available, grow, max_depth, false))?;
        Self::create(
            (plan, slots),
            NANO,
            ctx,
            max_depth,
            pool,
            grow,
            probe,
            None,
            oracle_reserve,
        )
    }
    pub(crate) fn new(
        (plan, slots): (Plan, usize),
        s: Shape,
        ctx: usize,
        max_depth: usize,
        pool: Pools,
        grow: bool,
        available: fn() -> Option<u64>,
    ) -> Result<Self> {
        Self::create(
            (plan, slots),
            s,
            ctx,
            max_depth,
            pool,
            grow,
            available,
            None,
            0,
        )
    }
    /// Explicit local OXSTQ1, OXSTQ2, or OXQ2H session. The checkpoint still supplies every dense tensor.
    pub fn open_stq(path: &Path, pack: &Path, ctx: usize, available: u64) -> Result<Self> {
        let pool = pool(&[])?;
        let workers = pool
            .prefill
            .as_ref()
            .unwrap_or(&pool.decode)
            .current_num_threads();
        let tokens = prefill_batch().min(ctx).max(MAX_VERIFY_ROWS + 1);
        let reserve = crate::stq::reserve(workers, tokens);
        let (mut plan, slots, oracle_reserve) = pool.decode.install(|| {
            load_local_plan(path, ctx, available.saturating_sub(reserve), false, 7, true)
        })?;
        let store = crate::stq::Store::open_sized(pack, &mut plan, workers, tokens)?;
        let slots = slots.min(store.payload_bytes().div_ceil(SLOT as usize));
        Self::create(
            (plan, slots),
            NANO,
            ctx,
            7,
            pool,
            false,
            system_available,
            Some(Box::new(store)),
            oracle_reserve,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn create(
        (plan, slots): (Plan, usize),
        s: Shape,
        ctx: usize,
        max_depth: usize,
        pool: Pools,
        grow: bool,
        available: fn() -> Option<u64>,
        stq: Option<Box<crate::stq::Store>>,
        oracle_pre_reserved: u64,
    ) -> Result<Self> {
        let kv_mode = weights::kv_mode();
        let initial =
            weights::initial(ctx, grow) as u64 * weights::kv_budget_mode(kv_mode) + SESSION;
        let mut cache = Cache::init(
            s,
            slots,
            stq.is_none().then_some(&plan),
            if plan.fleet {
                crate::cache::MtpSlots::Fixed(0)
            } else {
                crate::cache::MtpSlots::configured(max_depth)?
            },
        )?;
        if stq.is_some() {
            cache.decode.reserve_stq(s);
        }
        cache.stq = stq;
        if let Some(store) = &mut cache.stq {
            if store.is_vq() {
                let (store, arena) = cache.stq_ring();
                store.preload_if_full(arena)?;
            }
        }
        cache.attn_prefetch = attn_prefetch_mode(std::env::var("OXE_NEMO_ATTN_PREFETCH"))?;
        cache.trunk_experts = plan
            .blocks
            .iter()
            .take(40)
            .map(|(_, w)| w.expert_count())
            .sum();
        let oracle_mode = crate::oracle::parse_mode(std::env::var("OXE_NEMO_ORACLE_PREFETCH"))?;
        let oracle_horizon =
            crate::oracle::parse_horizon(std::env::var("OXE_NEMO_ORACLE_HORIZON"))?;
        #[cfg(feature = "npu-prefill")]
        let mut plan = plan;
        #[cfg(feature = "npu-prefill")]
        let mut drafter = if max_depth > 0 && !plan.fleet && plan.eagle3.is_none() {
            std::env::var_os("OXE_NEMO_VTCM_DRAFTER").and_then(|path| {
                vtcm::Drafter::open(plan.hmx.as_ref(), Path::new(&path), s.vocab).unwrap_or_else(
                    |err| {
                        eprintln!("Nano VTCM drafter unavailable, using CPU MTP: {err}");
                        None
                    },
                )
            })
        } else {
            None
        };
        let mut arena = Arena {
            prefill_scratch: Default::default(),
            cache,
            budget: slots as u64 * SLOT + initial + oracle_pre_reserved,
            charged: initial,
            oracle_charged: 0,
        };
        if oracle_mode != Mode::Off {
            arena.configure_oracle(oracle_mode, oracle_horizon, &plan.blocks, available)?;
        }
        #[cfg(feature = "npu-prefill")]
        if let Some(d) = drafter.as_mut() {
            match std::env::var("OXE_NEMO_ONLINE_DISTILL").as_deref() {
                Ok("1") => d.enable()?,
                Ok("auto") => d.auto = true,
                _ => {}
            }
        }
        let screen = if max_depth > 0 {
            crate::mtp_screen::Screen::configured(&plan, |bytes| arena.charge(bytes, available))?
        } else {
            None
        };
        let coarse = screen.as_ref().is_some_and(|s| s.coarse());
        let shared = Arc::new(NemoShared {
            rendezvous: std::env::var("OXE_NEMO_EXPERT_RENDEZVOUS")
                .or_else(|_| std::env::var("OXE_EXPERT_RENDEZVOUS"))
                .as_deref()
                == Ok("1"),
            hybrid: std::env::var("OXE_COHORT_KV_HYBRID").as_deref() == Ok("1"),
            kv_mode,
            screen: screen.map(Mutex::new),
            #[cfg(feature = "npu-prefill")]
            drafter,
            #[cfg(feature = "npu-prefill")]
            hmx: plan.hmx.take(),
            expert_overlap: Mode::read("OXE_NEMO_EXPERT_OVERLAP")?,
            spin: pool.spin,
            plan,
            pool: pool.decode,
            prefill_pool: pool.prefill,
            shape: s,
            mtp_enabled: max_depth > 0,
            // Rejection diagnostics must use the same ID range as the screen.
            draft_vocab: if coarse { s.vocab } else { draft_vocab(s)? },
            mtp_max: depth::parse_max(
                std::env::var("OXE_NEMO_MTP_MAX_DEPTH").ok().as_deref(),
                coarse,
            )?
            .min(max_depth.max(1)),
            prefix_enabled: std::env::var("OXE_NEMO_GDP_PREFIX").as_deref() != Ok("0"),
            ctx,
            grow,
            batch: prefill_batch(),
            arena: Mutex::new(arena),
            available,
        });
        Self::empty(shared)
    }
    /// Fork a committed local prefix into a private session. Charge the arena
    /// for the entire requested trajectory before copying any prompt rows.
    pub fn fork_prefix(&self, limit: usize) -> Result<Self> {
        if self.graph.remote.is_some()
            || self.graph.shared.plan.fleet
            || self.window.is_some()
            || !(self.tokens.len()..=self.ctx).contains(&limit)
        {
            return Err("Nano fork requires a committed local prefix".into());
        }
        let shared = self.shared();
        let mut peer = shared.new_session()?;
        {
            let mut arena = shared.lock()?;
            peer.ensure(&mut arena, limit)?;
        }
        for (dst, src) in peer.graph.kv.iter_mut().zip(&self.graph.kv) {
            let s = self.graph.s;
            for (index, dst, stride) in [
                (false, &mut dst.rows, 2 * src.words(s.att)),
                (true, &mut dst.index, src.index_words(s.idx)),
            ] {
                let (head, tail) = src.parts(index, stride);
                dst.extend_from_slice(head);
                dst.extend_from_slice(tail);
            }
        }
        peer.tokens.clone_from(&self.tokens);
        peer.bank.clone_from(&self.bank);
        peer.last.clone_from(&self.last);
        peer.last_mtp.clone_from(&self.last_mtp);
        peer.depth = self.depth;
        peer.graph.cancel.clone_from(&self.graph.cancel);
        if let Some(list) = &mut peer.adaptive {
            list.reset(&peer.tokens);
        }
        Ok(peer)
    }

    /// Report initialized accelerators after admission and fallback.
    pub fn active_backend(&self) -> &'static str {
        #[cfg(feature = "npu-prefill")]
        if self.graph.shared.hmx.is_some() {
            return "Hexagon NPU prefill";
        }
        #[cfg(target_os = "macos")]
        if crate::metal::enabled() {
            return "Metal prefill";
        }
        "CPU"
    }

    /// Clone the model handle so another thread can open independent chats.
    pub fn shared(&self) -> Arc<NemoShared> {
        self.graph.shared.clone()
    }
    fn empty(shared: Arc<NemoShared>) -> Result<Self> {
        let mtp_max = shared.mtp_max;
        let draft_vocab = shared.draft_vocab;
        let s = shared.shape;
        let ctx = shared.ctx;
        let reserved = weights::initial(ctx, shared.grow);
        let mut kv = Vec::new();
        for (block, w) in &shared.plan.blocks {
            let mut cache = super::graph::Kv::new(shared.kv_mode);
            if !w.m.is_empty() && block.mixer == super::descriptor::Mixer::Dsa {
                cache.reserve(s, reserved)?
            }
            kv.push(cache);
        }
        let route_path = std::env::var_os("OXE_NEMO_ROUTE_TRACE")
            .filter(|p| !p.is_empty())
            .map(Into::into);
        Ok(Self {
            #[cfg(feature = "npu-prefill")]
            draft_id: Arc::new(()),
            #[cfg(feature = "npu-prefill")]
            prior_hidden: if shared.online().is_some() && !shared.drafter.as_ref().unwrap().auto {
                Vec::with_capacity(crate::vdraft_train::H)
            } else {
                Vec::new()
            },
            #[cfg(feature = "npu-prefill")]
            pending_edges: shared
                .online()
                .filter(|_| !shared.drafter.as_ref().unwrap().auto)
                .map(|_| vec![Edge::default(); MAX_VERIFY_ROWS].into_boxed_slice()),
            adaptive: match AdaptiveDraftShortlist::eligible_head(&shared.plan) {
                Some(head) => AdaptiveDraftShortlist::configured(
                    head,
                    std::env::var_os("OXE_NEMO_DRAFT_VOCAB").is_some(),
                )?,
                None => None,
            },
            route_pass: 0,
            #[cfg(test)]
            trace: None,
            warm_worker: None,
            last_layer_tail: std::env::var("OXE_NEMO_LAST_LAYER_TAIL").as_deref() == Ok("1"),
            graph: Graph {
                prefix1: None,
                overlap: Default::default(),
                cancel: None,
                tile: shared.plan.mixer_tile,
                #[cfg(test)]
                cancel_after_tile: false,
                #[cfg(test)]
                serial_prep: false,
                #[cfg(test)]
                moe_outputs: None,
                gdp_buffers: Default::default(),
                stats: crate::stats::Stats {
                    draft_resident: match std::env::var("OXE_NEMO_DRAFT_RESIDENT_K") {
                        Err(std::env::VarError::NotPresent) => Some(4),
                        Ok(v) => v.parse().ok().filter(|k| (1..=10).contains(k)),
                        _ => None,
                    },
                    draft_raw: std::env::var("OXE_NEMO_DRAFT_RAW").as_deref() == Ok("1"),
                    miss_budget: match std::env::var("OXE_NEMO_MISS_GATE").as_deref() {
                        Ok("on" | "auto") => Some(
                            std::env::var("OXE_NEMO_MISS_GATE_MAX_COLD")
                                .ok()
                                .and_then(|v| v.parse().ok())
                                .unwrap_or(2),
                        ),
                        _ => None,
                    },
                    trace: route_path.as_ref().map(|_| Vec::new()),
                    detail: std::env::var("OXE_NEMO_STATS").as_deref() != Ok("0"),
                    ..Default::default()
                },
                shared,
                s,
                kv,
                warm: None,
                embeddings: Vec::with_capacity(8),
                remote: None,
            },
            route_path,
            ctx,
            cohort: false,
            reserved,
            wide_charge: 0,
            tokens: vec![],
            last: vec![],
            last_mtp: vec![],
            bank: vec![Gdp::default(); 40],
            scratch: vec![Gdp::default(); 40],
            logits: Default::default(),
            draft_logits: Default::default(),
            early_drop: std::env::var("OXE_NEMO_LMHEAD_EARLY_DROP").as_deref() != Ok("0"),
            draft_conf: std::env::var_os("OXE_NEMO_MTP_CONFIDENCE")
                .or_else(|| std::env::var_os("OXE_NEMO_DRAFT_CONF"))
                .map(|v| {
                    v.to_str()
                        .and_then(|s| s.parse::<f32>().ok())
                        .filter(|v| (0.0..=1.0).contains(v))
                        .ok_or("expected MTP confidence in 0..1")
                })
                .transpose()?,
            draft_vocab,
            window: None,
            depth: mtp_max,
            cycle_copy: std::env::var("OXE_NEMO_CYCLE_COPY").as_deref() == Ok("1"),
            control: Default::default(),
            counts: (0, 0),
        })
    }
    pub fn context(&self) -> usize {
        self.ctx
    }
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    pub fn curate_draft_vocab(&mut self, ids: &[u32]) {
        if let Some(list) = &mut self.adaptive {
            list.curate(ids);
            list.reset(&self.tokens);
        }
    }
    /// MTP and fused suffix proposals, excluding standalone copy blocks.
    pub fn cascade_counters(&self) -> ((u64, u64), (u64, u64)) {
        let s = &self.graph.stats;
        (
            (s.drafted, s.accepted),
            (s.fused_mtp_sam_drafts, s.fused_mtp_sam_accepted),
        )
    }
    pub fn counters(&self) -> (u64, u64) {
        self.counts
    }
    pub fn profile(&self) -> Vec<u8> {
        self.graph.shared.arena.lock().unwrap().cache.profile()
    }
    pub fn preload(&mut self, profile: &[u8]) -> Result<usize> {
        self.preload_owned(profile, |_| true)
    }
    fn preload_owned(&mut self, profile: &[u8], local: impl Fn(usize) -> bool) -> Result<usize> {
        let mut arena = self.graph.shared.lock()?;
        if arena.cache.stq.is_some() {
            return Err("MXFP4 profiles cannot preload STQ".into());
        }
        let n = self.graph.s.experts;
        let keys = 41 * n;
        let (data, counts, stride) = if let Some(bytes) = profile.strip_prefix(b"NEMOLF02") {
            let (table, ids) = bytes
                .split_at_checked(keys * 4)
                .ok_or("short Nano count table")?;
            let counts: Vec<_> = table
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| u32::from_le_bytes(*v))
                .collect();
            (ids, Some(counts), 4)
        } else if let Some(records) = profile.strip_prefix(b"NEMOLF01") {
            (records, None, 8)
        } else {
            (profile, None, 4)
        };
        if !data.len().is_multiple_of(stride) || data.len() > keys * stride {
            return Err("bad Nano profile size".into());
        }
        let mut jobs = vec![];
        let mut seen = vec![false; keys];
        let mut remaining = arena.cache.hint_limits();
        for record in data.chunks_exact(stride) {
            let k = u32::from_le_bytes(record[..4].try_into().unwrap()) as usize;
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
            if local(k / n) && *budget > 0 {
                *budget -= 1;
                let count = if let Some(table) = &counts {
                    table[k]
                } else if stride == 8 {
                    u32::from_le_bytes(record[4..].try_into().unwrap())
                } else {
                    1
                };
                jobs.push((k, count, expert.clone()))
            }
        }
        arena.cache.preload(&jobs)?;
        #[cfg(target_os = "linux")]
        arena.cache.collapse_preloaded();
        if let Some(mut table) = counts {
            for (b, bank) in table.chunks_exact_mut(n).enumerate() {
                if !local(b) {
                    bank.fill(0);
                }
            }
            arena.cache.restore_counts(&table);
        }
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
            if arena.cache.stq.is_some() {
                return Err("MXFP4 hints cannot warm STQ".into());
            }
            let mut remaining = arena.cache.hint_limits();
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
            (arena.cache.sidecar.clone(), arena.cache.io.readers.clone())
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
        #[cfg(feature = "npu-prefill")]
        if let Some(d) = &self.graph.shared.drafter {
            d.truncate(self.graph.shared.hmx.as_ref(), &self.draft_id, n);
        }
        self.tokens.truncate(n);
        for (i, kv) in self.graph.kv.iter_mut().enumerate() {
            kv.truncate(self.graph.s, n.saturating_sub(usize::from(i == 40)))
        }
    }
    pub fn reset(&mut self) {
        self.truncate(0);
        if let Some(list) = &mut self.adaptive {
            list.reset(&self.tokens);
        }
        self.last.clear();
        self.last_mtp.clear();
        self.window = None;
        self.bank = vec![Gdp::default(); 40];
        self.depth = self.graph.shared.mtp_max;
        self.control = Default::default();
    }
    pub fn snapshot_bytes(&self) -> usize {
        point_bytes(&self.bank, &self.tokens, &self.last, &self.last_mtp)
    }
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            depth: self.depth,
            kv_mode: self.graph.shared.kv_mode,
            fingerprint: self.graph.shared.plan.fingerprint,
            gdp: self.bank.clone(),
            tokens: self.tokens.clone(),
            last: self.last.clone(),
            last_mtp: self.last_mtp.clone(),
        }
    }
    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        if s.kv_mode != self.graph.shared.kv_mode
            || s.fingerprint != self.graph.shared.plan.fingerprint
        {
            return Err("Nano snapshot model or dense quantization mismatch".into());
        }
        if !self.tokens.starts_with(&s.tokens) {
            return Err("Nano snapshot no longer matches KV prefix".into());
        }
        self.truncate(s.tokens.len());
        if let Some(list) = &mut self.adaptive {
            list.reset(&self.tokens);
        }
        self.window = None;
        self.last.clone_from(&s.last);
        self.last_mtp.clone_from(&s.last_mtp);
        self.bank.clone_from(&s.gdp);
        self.depth = s.depth.min(self.graph.shared.mtp_max);
        self.control = Default::default();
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
    #[cfg(feature = "npu-prefill")]
    pub fn finish_distill(&mut self) {
        if self.pending_edges.is_some() {
            self.flush_edges(usize::MAX);
            self.window = None;
        }
    }
    /// Validate once, before any response tokens are emitted. Do not mutate
    /// the plan used by strict sessions, prefix stores or snapshots.
    pub fn attach_fast_stq(&mut self, path: &Path) -> Result<()> {
        let shared = &self.graph.shared;
        if shared.plan.fleet || self.graph.remote.is_some() {
            return Err("STQ requires local experts".into());
        }
        let mut arena = shared.lock()?;
        if arena.cache.fast_ring_attached() || arena.cache.stq.is_some() {
            return Err("Nano STQ store already attached".into());
        }
        // Server STQ never processes prompt batches, only decode and verification.
        let workers = shared.pool.current_num_threads();
        let tokens = MAX_VERIFY_ROWS + 1;
        let reserve = crate::stq::reserve(workers, tokens);
        // Maximum Metal submission is ten eight-row panels including
        // the split W2 reduction and the shared activation staging area.
        #[cfg(target_os = "macos")]
        let reserve = reserve
            + if crate::metal::trellis_enabled() {
                17 << 20
            } else {
                0
            };
        arena.charge(reserve, shared.available)?;
        match crate::stq::Store::validated(path, &shared.plan, workers, tokens) {
            Ok((store, _)) => {
                arena.cache.decode.reserve_stq(shared.shape);
                arena.cache.attach_stq(store);
            }
            Err(e) => {
                arena.release(reserve, shared.available);
                return Err(e);
            }
        }
        Ok(())
    }
    pub fn release_fast_stq_ring(&mut self) -> Result<()> {
        self.graph.shared.lock()?.cache.release_ring();
        Ok(())
    }
    pub fn set_spectral_decode(&mut self, active: bool) {
        self.graph.stats.spectral = active;
    }
    #[cfg(target_os = "macos")]
    pub fn set_metal_spectral_decode(&mut self, active: bool) {
        self.graph.stats.metal_spectral = active;
    }
    pub fn set_fast_sigma_decode(&mut self, active: bool) {
        self.graph.stats.fast_sigma = active;
    }
    pub fn set_adaptive_verify(&mut self, enabled: bool) {
        self.graph.stats.governor.configure(enabled, 10);
    }
    pub fn set_fast_stq_decode(&mut self, active: bool) {
        self.graph.stats.fast_stq = active;
    }
    pub fn begin_request(&mut self) {
        self.graph.stats = crate::stats::Stats {
            trace: self.route_path.as_ref().map(|_| Vec::new()),
            detail: self.graph.stats.detail,
            draft_resident: self.graph.stats.draft_resident,
            draft_raw: self.graph.stats.draft_raw,
            miss_budget: self.graph.stats.miss_budget,
            ..Default::default()
        }
    }
    #[cfg(feature = "testkit")]
    pub fn evaluated_tokens(&self) -> u64 {
        self.graph.stats.tokens
    }
    pub fn detailed_stats(&self) -> bool {
        self.graph.stats.detail
    }
    pub fn record_sampling(&mut self, elapsed: std::time::Duration) {
        self.graph.stats.sampling += elapsed;
        self.graph.stats.outside += elapsed;
    }
    fn timed<T>(&mut self, run: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if !self.graph.stats.detail {
            return run(self);
        }
        let base = self.tokens.len();
        let before = self.graph.stats.backbone;
        let start = std::time::Instant::now();
        let result = run(self)?;
        self.graph.stats.outside += start
            .elapsed()
            .saturating_sub(self.graph.stats.backbone - before);
        self.graph.stats.committed += (self.tokens.len() - base) as u64;
        Ok(result)
    }
    pub fn spec_times(&self) -> (f64, f64) {
        let s = &self.graph.stats;
        (s.draft_time.as_secs_f64(), s.verify_time.as_secs_f64())
    }
    /// Cumulative misses, route hits, cold decode loads and GDP DSP microseconds.
    pub fn expert_counters(&self) -> [u64; 4] {
        let s = &self.graph.stats;
        [s.misses, s.hits, s.decode_misses, s.hmx_gdp_dsp_us]
    }
    pub fn stats(&self) -> String {
        // Never wait on a concurrent forward just to report diagnostics.
        let arena = self.graph.shared.arena.try_lock().ok();
        let slots = arena
            .as_ref()
            .map_or_else(String::new, |a| format!(" slots={}", a.cache.capacity()));
        let mut stats = format!(
            "dense={}{slots} kv_fp8_enabled={} kv_tq4_enabled={} kv_bytes_per_token={} {} attn_prefetch_layers={} attn_prefetch_submitted={} attn_prefetch_hits={} expert_overlap={}",
            self.graph.shared.plan.dense.name(), self.kv_fp8_enabled(), self.kv_tq4_enabled(), self.kv_row_bytes(),
            self.graph.stats,
            self.graph.stats.attn_prefetch_layers,
            self.graph.stats.attn_prefetch_submitted,
            self.graph.stats.attn_prefetch_hits,
            self.graph.shared.expert_overlap
        );
        let s = &self.graph.stats;
        #[cfg(feature = "npu-prefill")]
        if let Some(experts) = self
            .graph
            .shared
            .hmx
            .as_ref()
            .and_then(|h| h.mxfp4_experts.as_ref())
        {
            experts.append_stats(&mut stats);
        }
        if s.spectral_rows != 0 || s.route_prefetched != 0 || s.spectral {
            stats.push_str(&format!(
                " route_prefetched={} spectral_rows={} spectral_skipped={}",
                s.route_prefetched, s.spectral_rows, s.spectral_skipped
            ));
        }
        if s.w1_sigma_rows_total > 0 {
            stats.push_str(&format!(
                " w1_sigma_rows_total={} w1_sigma_rows_pruned={} w1_sigma_exact_cs_pruned={}",
                s.w1_sigma_rows_total, s.w1_sigma_rows_pruned, s.w1_sigma_exact_cs_pruned
            ));
        }
        if self.graph.shared.rendezvous || self.graph.shared.hybrid {
            stats.push_str(&format!(" rendezvous_batches={} rendezvous_tokens={} rendezvous_unique_experts={} rendezvous_expert_reuses={} rendezvous_weight_bytes_saved={} cohort_hybrid_sessions={} cohort_hybrid_shared_tokens={} cohort_hybrid_kv_bytes_saved={}",s.rendezvous_batches,s.rendezvous_tokens,s.rendezvous_unique_experts,s.rendezvous_expert_reuses,s.rendezvous_weight_bytes_saved,s.cohort_hybrid_sessions,s.cohort_hybrid_shared_tokens,s.cohort_hybrid_kv_bytes_saved));
        }
        if let Some(arena) = arena {
            stats.push_str(&arena.cache.zip_stats());
            if let Some(store) = &arena.cache.stq {
                stats.push_str(&store.stats(arena.cache.capacity() * SLOT as usize));
            } else if let Some(info) = arena.cache.fast_stats() {
                stats.push_str(&info);
            }
            if arena.cache.stq.is_some() || arena.cache.fast_ring_attached() {
                stats.push_str(&format!(
                    " stq_routes={} stq_misses={}",
                    self.graph.stats.stq_routes, self.graph.stats.stq_misses
                ));
            }
            let evicted =
                self.graph.stats.oracle_evicted_unused + arena.cache.oracle_peek_evicted();
            if arena.cache.oracle_enabled()
                || self.graph.stats.oracle_enqueued > 0
                || self.graph.stats.oracle_hits > 0
                || evicted > 0
            {
                let rate = if self.graph.stats.oracle_enqueued == 0 {
                    0.0
                } else {
                    100.0 * self.graph.stats.oracle_hits as f64
                        / self.graph.stats.oracle_enqueued as f64
                };
                stats.push_str(&format!(
                    " oracle_enqueued={} oracle_hits={} oracle_evicted_unused={} oracle_hit_rate={:.2}%",
                    self.graph.stats.oracle_enqueued,
                    self.graph.stats.oracle_hits,
                    evicted,
                    rate
                ));
            }
        }
        #[cfg(feature = "npu-prefill")]
        if let Some(o) = self.graph.shared.online() {
            return stats + &o.stats();
        }
        stats
    }
    pub fn recycle_logits(&mut self, row: Row) {
        if row.len() == self.graph.s.vocab && row.capacity() <= self.graph.s.vocab * 2 {
            self.logits.recycle(row);
        }
    }
    fn head(&mut self, h: &[Row], draft: bool) -> Result<Batch> {
        self.project_head(h, draft, &[])
    }
    fn project_head(&mut self, h: &[Row], draft: bool, proposals: &[u32]) -> Result<Batch> {
        let start = std::time::Instant::now();
        let (rows, buffers) = if draft {
            (self.draft_vocab, &mut self.draft_logits)
        } else {
            (self.graph.s.vocab, &mut self.logits)
        };
        let head = &self.graph.shared.plan.root.m["output"];
        let input = crate::q8::Shared::new(h);
        if let Some(map) = &self.graph.shared.plan.latin {
            // Proposal IDs are in original vocabulary space. Score all verify
            // lanes together and exclude padding before winner selection.
            let count = map.prefix(rows).len();
            if count == 0 {
                return Err("empty Nano vocabulary".into());
            }
            let mut y = head.project(&input, count.next_multiple_of(4), buffers);
            for row in &mut y {
                if !finite_logits(&row[..count]) {
                    return Err("nonfinite Nano logits".into());
                }
                map.scatter(row, rows);
            }
            self.graph.stats.head += start.elapsed();
            return Ok(y);
        }
        let y = if proposals.is_empty() || draft {
            head.project(&input, rows, buffers)
        } else if let Some(out) = head.project_metal(&input, rows) {
            out
        } else {
            head.verify(&input, proposals, buffers)
        };
        self.graph.stats.head += start.elapsed();
        if !y.iter().all(|row| finite_logits(row)) {
            return Err("nonfinite Nano logits".into());
        }
        Ok(y)
    }
    fn ensure(&mut self, arena: &mut Arena, additional: usize) -> Result<()> {
        if self.cohort
            && self.graph.kv.iter().any(|k| {
                k.prefix
                    .as_ref()
                    .is_some_and(|p| p.index.len() != k.shared * k.index_words(self.graph.s.idx))
            })
        {
            self.detach(arena)?;
        }
        let end = self.tokens.len() + additional;
        if end <= self.reserved {
            return Ok(());
        }
        let next = end.next_multiple_of(CHUNK).min(self.ctx);
        let bytes =
            (next - self.reserved) as u64 * weights::kv_budget_mode(self.graph.shared.kv_mode);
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
    fn draft_seed<'a>(last: &'a Row, last_mtp: &'a Row) -> &'a Row {
        if last_mtp.is_empty() {
            last
        } else {
            last_mtp
        }
    }

    fn commit_rows(
        &mut self,
        cache: &mut Cache,
        tokens: &[u32],
        h: &[Row],
        mtp: Option<&[Row]>,
        anchor: bool,
        inputs: Option<&[f32]>,
    ) -> Result<()> {
        if self.graph.shared.mtp_enabled && !(anchor && tokens.len() == 1) {
            let start = std::time::Instant::now();
            let first = anchor || self.last.is_empty();
            let teacher = &tokens[usize::from(first)..];
            if !teacher.is_empty() {
                let prev = (!first)
                    .then(|| Self::draft_seed(&self.last, &self.last_mtp))
                    .into_iter()
                    .chain(&mtp.unwrap_or(h)[..tokens.len() - 1]);
                self.graph.mtp_with_inputs(
                    cache,
                    teacher,
                    prev,
                    false,
                    inputs.map(|rows| &rows[usize::from(first) * self.graph.s.d..]),
                )?;
            }
            let elapsed = start.elapsed();
            if !teacher.is_empty() && tokens.len() <= 8 {
                self.control
                    .teacher(elapsed.as_secs_f64() * 1000. / teacher.len() as f64);
            }
            if self.detailed_stats() {
                self.graph.stats.teacher += elapsed;
            }
        }
        self.last.clone_from(&h[tokens.len() - 1]);
        if let Some(rows) = mtp {
            self.last_mtp.clone_from(&rows[tokens.len() - 1]);
        }
        self.tokens.extend_from_slice(tokens);
        Ok(())
    }
    pub fn set_cancel(&mut self, flag: Option<Arc<std::sync::atomic::AtomicBool>>) {
        self.graph.cancel = flag;
    }
    #[cfg(feature = "npu-prefill")]
    pub fn set_distill_fast(&mut self, fast: bool) {
        let Some(d) = self.graph.shared.drafter.as_ref().filter(|d| d.auto) else {
            return;
        };
        if fast == self.pending_edges.is_some() {
            return;
        }
        // Successful generations already settled their window in finish_distill.
        self.window = None;
        if fast && d.enable().is_ok() {
            self.pending_edges = Some(vec![Edge::default(); MAX_VERIFY_ROWS].into_boxed_slice());
            self.prior_hidden = Vec::with_capacity(crate::vdraft_train::H);
        } else {
            self.pending_edges = None;
        }
    }
    // A server stop can shorten a verified burst. Send only the retained
    // seeds when rewind resolves it or another forward closes the window.
    #[cfg(feature = "npu-prefill")]
    fn flush_edges(&self, keep: usize) {
        if let (Some(edges), Some(w)) = (&self.pending_edges, &self.window) {
            let o = self.graph.shared.online().unwrap();
            for (i, edge) in edges
                .iter()
                .take(keep.min(self.tokens.len() - w.base))
                .enumerate()
            {
                o.send(
                    if i == 0 {
                        &w.previous
                    } else {
                        &w.hidden.hidden[i - 1]
                    },
                    edge,
                );
            }
        }
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Row> {
        self.timed(|this| this.forward_checked(tokens, true))
    }
    pub fn decode(&mut self, token: u32) -> Result<Row> {
        self.timed(|this| this.forward_checked(&[token], false))
    }
    /// Exact `0-ULP` greedy single-token decode. Uses the `4+1` Q5Had `lm_head` screen when
    /// no consumer needs full logits (`latin`, `adaptive`, or `online` distill).
    pub fn decode_top1(&mut self, token: u32) -> Result<(u32, f32)> {
        let needs_full = self.graph.shared.plan.latin.is_some() || self.adaptive.is_some();
        #[cfg(feature = "npu-prefill")]
        let needs_full = needs_full || self.pending_edges.is_some();
        if needs_full {
            let row = self.decode(token)?;
            let id = winner(&row);
            let score = row.get(id as usize).copied().unwrap_or(0.0);
            self.recycle_logits(row);
            return Ok((id, score));
        }
        self.timed(|this| {
            this.check(std::slice::from_ref(&token))?;
            let shared = this.graph.shared.clone();
            let mut arena = shared.lock()?;
            this.ensure(&mut arena, 1)?;
            let cache = &mut arena.cache;
            shared.decode_pool(1).install(|| {
                this.forward_inner(cache, &[token], false, false)?;
                let start = std::time::Instant::now();
                let last = std::mem::take(&mut this.last);
                let head = &shared.plan.root.m["output"];
                let input = crate::q8::Shared::new(std::slice::from_ref(&last));
                let res = head.argmax(&input, this.graph.s.vocab, &mut this.logits);
                this.last = last;
                this.graph.stats.head += start.elapsed();
                res
            })
        })
    }
    /// Advance one to eight independent sessions in input order. All rows
    /// must share one model arena. Commit only after the complete head and
    /// teacher pass succeed, so a failed round can be retried unchanged.
    pub fn decode_batch(sessions: &mut [&mut Self], tokens: &[u32]) -> Result<Batch> {
        if !(1..=8).contains(&sessions.len()) || sessions.len() != tokens.len() {
            return Err("expected one token per Nano session (1..=8)".into());
        }
        let shared = sessions[0].shared();
        for (e, t) in sessions.iter().zip(tokens) {
            if !Arc::ptr_eq(&shared, &e.graph.shared) || e.graph.remote.is_some() {
                return Err("Nano batch requires a single local arena".into());
            }
            e.check(std::slice::from_ref(t))?;
            crate::graph::check_cancel(e.graph.cancel.as_deref())?;
        }
        #[cfg(feature = "npu-prefill")]
        let _active = shared.online().map(online::Online::enter);
        let mut arena = shared.lock()?;
        if shared.hybrid && sessions.len() > 1 {
            Self::coalesce(sessions, &mut arena);
        }
        for e in &mut *sessions {
            e.ensure(&mut arena, 1)?;
        }
        let cache = &mut arena.cache;
        shared.decode_pool(sessions.len()).install(|| {
            // A provisional burst owns its old GDP bank until the next
            // successful commit. Keep that rewind point on an error.
            let saved: Vec<_> = sessions
                .iter_mut()
                .map(|e| {
                    e.window
                        .is_some()
                        .then(|| std::mem::replace(&mut e.scratch, vec![Gdp::default(); 40]))
                })
                .collect();
            let result = Self::batch_inner(sessions, tokens, cache, shared.mtp_enabled);
            match result {
                Ok((trunk, logits)) => {
                    let mut mtp = trunk.mtp.into_iter().flatten();
                    for (((e, h), t), row) in sessions
                        .iter_mut()
                        .zip(trunk.hidden)
                        .zip(tokens)
                        .zip(&logits)
                    {
                        #[cfg(feature = "npu-prefill")]
                        if let Some(o) = shared.online().filter(|_| e.pending_edges.is_some()) {
                            e.flush_edges(usize::MAX);
                            let mut edge = Edge::default();
                            online::capture(&mut edge, *t, row);
                            o.send(&e.last, &edge);
                        }
                        e.window = None;
                        std::mem::swap(&mut e.bank, &mut e.scratch);
                        e.last = h;
                        if let Some(seed) = mtp.next() {
                            e.last_mtp = seed;
                        }
                        e.tokens.push(*t);
                        if let Some(list) = &mut e.adaptive {
                            list.observe(std::slice::from_ref(t));
                            list.learn(row);
                        }
                        e.graph.stats.tokens += 1;
                        e.graph.stats.decode_tokens += 1;
                        e.graph.stats.committed += 1;
                    }
                    Ok(logits)
                }
                Err(err) => {
                    for (e, old) in sessions.iter_mut().zip(saved) {
                        if let Some(bank) = old {
                            e.scratch = bank;
                        }
                        e.truncate(e.tokens.len());
                    }
                    Err(err)
                }
            }
        })
    }

    /// Score packed causal chains, returning the retained target logits
    /// per session. A mismatch commits its input, never the rejected draft.
    pub fn verify_batch(sessions: &mut [&mut Self], chains: &[&[u32]]) -> Result<Vec<Batch>> {
        if !(1..=8).contains(&sessions.len())
            || sessions.len() != chains.len()
            || chains.iter().any(|c| !(1..=17).contains(&c.len()))
            || chains.iter().map(|c| c.len()).sum::<usize>() > 64
        {
            return Err("invalid Nano verify batch".into());
        }
        let shared = sessions[0].shared();
        for (e, c) in sessions.iter().zip(chains) {
            if !Arc::ptr_eq(&shared, &e.graph.shared) || e.graph.remote.is_some() {
                return Err("Nano batch requires a single local arena".into());
            }
            e.check(c)?;
            crate::graph::check_cancel(e.graph.cancel.as_deref())?;
        }
        let tokens: Vec<_> = chains.iter().flat_map(|c| c.iter().copied()).collect();
        let mut arena = shared.lock()?;
        for (e, c) in sessions.iter_mut().zip(chains) {
            e.ensure(&mut arena, c.len())?;
        }
        let cache = &mut arena.cache;
        let bases: Vec<_> = sessions
            .iter()
            .map(|e| (e.tokens.len(), e.last.clone(), e.last_mtp.clone()))
            .collect();
        // Use the largest dense projection as a work estimate. For tiny
        // matrices the per-layer forks cost more than the products.
        let shape = shared.shape;
        let work = tokens
            .len()
            .saturating_mul(shape.d)
            .saturating_mul(shape.d.max(shape.dense).max(shape.latent));
        let mut verify = || {
            let (first, rest) = sessions.split_first_mut().unwrap();
            let mut peers: Vec<_> = rest
                .iter_mut()
                .zip(&chains[1..])
                .map(|(e, c)| crate::graph::Peer {
                    rows: c.len(),
                    bank: &e.bank,
                    scratch: &mut e.scratch,
                    kv: &mut e.graph.kv,
                })
                .collect();
            let mut journal: Journal = (0..40).map(|_| Vec::new()).collect();
            let hidden = first.graph.sessions(
                cache,
                &tokens,
                &mut first.scratch,
                &first.bank,
                &mut peers,
                &mut journal,
            )?;
            let mut logits = first.head(&hidden.hidden, false)?.into_iter();
            let mut offset = 0;
            let mut out = Vec::with_capacity(chains.len());
            for (e, c) in sessions.iter_mut().zip(chains) {
                let mut rows: Batch = logits.by_ref().take(c.len()).collect();
                let keep = 1 + c[1..]
                    .iter()
                    .zip(&rows)
                    .take_while(|(t, row)| **t == winner(row))
                    .count();
                if keep < c.len() {
                    e.truncate(e.tokens.len() + keep);
                    replay(
                        &shared.plan,
                        e.graph.s,
                        &mut e.scratch,
                        &e.bank,
                        &journal,
                        &mut e.graph.gdp_buffers,
                        offset..offset + keep,
                        #[cfg(feature = "npu-prefill")]
                        shared.hmx.as_ref(),
                        #[cfg(feature = "npu-prefill")]
                        &mut e.graph.stats,
                    )?;
                }
                rows.truncate(keep);
                out.push(rows);
                offset += c.len();
            }
            let mut offset = 0;
            for ((e, c), rows) in sessions.iter_mut().zip(chains).zip(&out) {
                let range = offset..offset + rows.len();
                let mtp = hidden.mtp.as_ref().map(|rows| &rows[range.clone()]);
                e.commit_rows(
                    cache,
                    &c[..rows.len()],
                    &hidden.hidden[range],
                    mtp,
                    false,
                    None,
                )?;
                offset += c.len();
            }
            for ((e, c), rows) in sessions.iter_mut().zip(chains).zip(&out) {
                e.window = None;
                std::mem::swap(&mut e.bank, &mut e.scratch);
                if let Some(list) = &mut e.adaptive {
                    for (t, row) in c.iter().zip(rows) {
                        list.observe(std::slice::from_ref(t));
                        list.learn(row);
                    }
                }
                e.graph.stats.tokens += c.len() as u64;
                e.graph.stats.decode_tokens += c.len() as u64;
                e.graph.stats.committed += rows.len() as u64;
            }
            Ok(out)
        };
        let result = shared.verify_pool(tokens.len()).install(|| {
            if work <= 16 * 1024 {
                crate::dispatch::inline(verify)
            } else {
                verify()
            }
        });
        if result.is_err() {
            for (e, (n, last, last_mtp)) in sessions.iter_mut().zip(bases) {
                e.last = last;
                e.last_mtp = last_mtp;
                e.truncate(n);
                e.window = None;
            }
        }
        result
    }

    fn batch_inner(
        sessions: &mut [&mut Self],
        tokens: &[u32],
        cache: &mut Cache,
        teacher: bool,
    ) -> Result<(crate::graph::TrunkRows, Batch)> {
        let (first, rest) = sessions.split_first_mut().unwrap();
        if let Some(trace) = &mut first.graph.stats.trace {
            trace.clear();
        }
        let mut peers: Vec<_> = rest
            .iter_mut()
            .map(|e| crate::graph::Peer {
                rows: 1,
                bank: &e.bank,
                scratch: &mut e.scratch,
                kv: &mut e.graph.kv,
            })
            .collect();
        let hidden = first.graph.sessions(
            cache,
            tokens,
            &mut first.scratch,
            &first.bank,
            &mut peers,
            &mut vec![],
        )?;
        let logits = first.head(&hidden.hidden, false)?;
        if teacher && rest.is_empty() {
            if !first.last.is_empty() {
                first.graph.mtp(
                    cache,
                    tokens,
                    std::slice::from_ref(Self::draft_seed(&first.last, &first.last_mtp)),
                    false,
                )?;
            }
        } else if teacher {
            let mut ids = vec![];
            let mut prev = vec![];
            for (e, &t) in sessions.iter().zip(tokens) {
                if !e.last.is_empty() {
                    ids.push(t);
                    prev.push(Self::draft_seed(&e.last, &e.last_mtp).clone());
                }
            }
            if !ids.is_empty() {
                let packed = sessions[0].graph.teacher_rows(&ids, &prev)?;
                let s = sessions[0].graph.s;
                let dest = sessions
                    .iter_mut()
                    .filter(|e| !e.last.is_empty())
                    .map(|e| &mut e.graph.kv[40]);
                packed.distribute(s, dest);
            }
        }
        Ok((hidden, logits))
    }

    fn forward_checked(&mut self, tokens: &[u32], prefilling: bool) -> Result<Row> {
        self.forward_projected(tokens, prefilling, true)
    }
    fn forward_projected(&mut self, tokens: &[u32], prefilling: bool, score: bool) -> Result<Row> {
        self.check(tokens)?;
        let shared = self.graph.shared.clone();
        #[cfg(feature = "npu-prefill")]
        let _active = shared.online().map(online::Online::enter);
        let mut arena = shared.lock()?;
        if prefilling && self.cohort {
            self.detach(&mut arena)?;
        }
        self.ensure(&mut arena, tokens.len())?;
        #[cfg(feature = "npu-prefill")]
        let _stream = if prefilling {
            match shared
                .hmx
                .as_ref()
                .filter(|rt| rt.uses_prefill_device(tokens.len().min(shared.batch)))
                .map(crate::hmx::Stream::start)
                .transpose()
            {
                Ok(guard) => guard,
                Err(e) => {
                    self.reset();
                    return Err(e);
                }
            }
        } else {
            None
        };
        // Only one forward owns the arena. Park large reusable buffers
        // here between calls so idle sessions do not multiply the budget.
        let wide = prefilling && tokens.len().min(shared.batch) > 8;
        if wide {
            std::mem::swap(&mut self.graph.gdp_buffers, &mut arena.prefill_scratch);
        }
        let cache = &mut arena.cache;
        if wide {
            cache.swap_readers();
        }
        let pool = if prefilling {
            shared.wide_pool()
        } else {
            shared.decode_pool(tokens.len())
        };
        let result = pool.install(|| self.forward_inner(cache, tokens, prefilling, score));
        if wide {
            cache.swap_readers();
            std::mem::swap(&mut self.graph.gdp_buffers, &mut arena.prefill_scratch);
        }
        result
    }
    fn append_routes(&mut self) -> std::io::Result<()> {
        use std::io::Write;
        let (Some(path), Some(rows)) = (&self.route_path, &self.graph.stats.trace) else {
            return Ok(());
        };
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        file.lock()?;
        let empty = file.metadata()?.len() == 0;
        let mut out = std::io::BufWriter::new(file);
        if empty {
            writeln!(out, "pass,block,expert,rows,mass,resident,cold_bytes")?;
        }
        for &(b, id, n, mass, resident) in rows {
            let cold = if resident { 0 } else { 3_342_336 };
            writeln!(
                out,
                "{},{b},{id},{n},{mass},{resident},{cold}",
                self.route_pass
            )?;
        }
        out.flush()?;
        self.route_pass += 1;
        Ok(())
    }
    fn forward_inner(
        &mut self,
        cache: &mut Cache,
        tokens: &[u32],
        prefilling: bool,
        score: bool,
    ) -> Result<Row> {
        let rollback = (prefilling
            && (tokens.len() > self.graph.tile || cache.stq.is_some())
            && self.graph.cancel.is_some())
        .then(|| self.snapshot());
        #[cfg(feature = "npu-prefill")]
        self.flush_edges(usize::MAX);
        #[cfg(feature = "npu-prefill")]
        if !prefilling && self.pending_edges.is_some() {
            self.prior_hidden.clear();
            if self.last.len() <= crate::vdraft_train::H {
                self.prior_hidden.extend_from_slice(&self.last);
            }
        }
        self.window = None;
        for t in tokens.chunks(if prefilling {
            self.graph.shared.batch
        } else {
            8
        }) {
            let mut journal = Journal::new();
            if let Some(rows) = &mut self.graph.stats.trace {
                rows.clear();
            }
            // Block 40 teacher forcing consumes h[..T-1], including across
            // tiles. Only the CPU trunk without a teacher can discard them.
            let tail = prefilling
                && self.last_layer_tail
                && t.len() > 1
                && !self.graph.shared.mtp_enabled
                && self.graph.shared.plan.eagle3.is_none()
                && self.graph.remote.is_none();
            #[cfg(feature = "npu-prefill")]
            let tail = tail && self.graph.shared.hmx.is_none();
            #[cfg(test)]
            let tail = tail && self.trace.is_none();
            let mode = if tail {
                TrunkMode::PrefillLast
            } else if prefilling {
                TrunkMode::Prefill
            } else {
                TrunkMode::Decode
            };
            let h = match self
                .graph
                .trunk(cache, t, &mut self.bank, &mut journal, None, mode)
            {
                Ok(h) => h,
                Err(e) => {
                    if e.starts_with("[cancelled]") {
                        if let Some(snapshot) = rollback {
                            self.restore(&snapshot)?;
                            return Err(e);
                        }
                    }
                    self.reset();
                    return Err(e);
                }
            };
            #[cfg(test)]
            if let Some(trace) = &mut self.trace {
                trace.extend_from_slice(&h.hidden);
            }
            if prefilling {
                if let Err(e) = self.append_routes() {
                    eprintln!("Nano route trace disabled: {e}");
                    self.route_path = None;
                    self.graph.stats.trace = None;
                }
            }
            if tail {
                self.last.clone_from(&h.hidden[0]);
                self.tokens.extend_from_slice(t);
                continue;
            }
            for (i, chunk) in t.chunks(self.graph.tile).enumerate() {
                let range = i * self.graph.tile..i * self.graph.tile + chunk.len();
                let mtp = h.mtp.as_ref().map(|rows| &rows[range.clone()]);
                if let Err(e) = self.commit_rows(cache, chunk, &h.hidden[range], mtp, false, None) {
                    self.reset();
                    return Err(e);
                }
            }
        }
        if !score {
            // X-ray reads only router telemetry, never logits.
            return Ok(Vec::new());
        }
        let last = std::mem::take(&mut self.last);
        let result = self.head(std::slice::from_ref(&last), false);
        self.last = last;
        let row = result?.pop().unwrap();
        #[cfg(feature = "npu-prefill")]
        if !prefilling && self.pending_edges.is_some() {
            let mut edge = Edge::default();
            online::capture(&mut edge, tokens[0], &row);
            self.graph
                .shared
                .online()
                .unwrap()
                .send(&self.prior_hidden, &edge);
        }
        if let Some(list) = &mut self.adaptive {
            list.observe(tokens);
            list.learn(&row);
        }
        Ok(row)
    }
    pub fn burst(&mut self, token: u32, copy: &[u32], limit: usize) -> Result<(Vec<u32>, Batch)> {
        self.burst_with_tail(token, copy, limit, |_, _| Vec::new())
    }

    /// On a confident MTP fallback, propose a copy from the anchor and draft
    /// without committing either. The callback receives the remaining row budget.
    pub fn burst_with_tail(
        &mut self,
        token: u32,
        copy: &[u32],
        limit: usize,
        tail: impl FnOnce(&[u32], usize) -> Vec<u32> + Send,
    ) -> Result<(Vec<u32>, Batch)> {
        self.burst_with_sources(token, (copy, false), limit, |prefix, cap| {
            (tail(prefix, cap), false)
        })
    }

    /// Each proposal carries a flag distinguishing episodic rows from SAM.
    pub fn burst_with_sources(
        &mut self,
        token: u32,
        copy: (&[u32], bool),
        limit: usize,
        tail: impl FnOnce(&[u32], usize) -> (Vec<u32>, bool) + Send,
    ) -> Result<(Vec<u32>, Batch)> {
        self.burst_gated(token, copy, limit, tail, |_, _, _| true)
            .map(|(extra, rows, _)| (extra, rows))
    }

    /// Additional request-local veto for sequential MTP only. Copy and
    /// accelerator proposals still go through the same target verifier.
    /// The final flag reports a sequential MTP attempt, even if the first
    /// row failed the native confidence check before reaching `allow`.
    pub fn burst_gated(
        &mut self,
        token: u32,
        copy: (&[u32], bool),
        limit: usize,
        tail: impl FnOnce(&[u32], usize) -> (Vec<u32>, bool) + Send,
        allow: impl FnMut(u32, f64, usize) -> bool + Send,
    ) -> Result<(Vec<u32>, Batch, bool)> {
        self.timed(|this| this.burst_checked(token, copy, limit, tail, allow))
    }

    pub fn row_gate(&self) -> impl Fn(usize, f64, f64) -> bool + use<> {
        let control = self.control;
        move |drafts, expected, probability| {
            drafts < 7 && control.profitable(drafts, expected, probability)
        }
    }

    pub fn last_hidden(&self) -> &[f32] {
        &self.last
    }

    /// Hidden state *before* the rejected edge's anchor, available at the
    /// corresponding lookup time without running the anchor through the trunk.
    pub fn rejection(&self) -> Option<(u32, u32, &[f32])> {
        let w = self.window.as_ref()?;
        let (draft, target) = w.rejection?;
        let kept = self.tokens.len() - w.base;
        let hidden = if kept == 1 {
            &w.previous
        } else {
            &w.hidden.hidden[kept - 2]
        };
        Some((draft, target, hidden))
    }
    fn burst_checked(
        &mut self,
        token: u32,
        proposal: (&[u32], bool),
        limit: usize,
        tail: impl FnOnce(&[u32], usize) -> (Vec<u32>, bool) + Send,
        allow: impl FnMut(u32, f64, usize) -> bool + Send,
    ) -> Result<(Vec<u32>, Batch, bool)> {
        let copy = proposal.0;
        self.check(&[token])?;
        let cap = if copy.len() > 7 && !proposal.1 && !self.graph.shared.plan.fleet {
            self.control.copy_cap(copy.len())
        } else {
            7
        };
        let room = (self.ctx - self.tokens.len() - 1).min(cap).min(limit);
        let draft = if copy.is_empty() {
            if room == 0 || !self.graph.shared.mtp_enabled || self.last.is_empty() {
                0
            } else {
                self.control
                    .next(room.min(self.graph.shared.mtp_max), self.depth)
            }
        } else {
            copy.len()
        };
        let shared = self.graph.shared.clone();
        #[cfg(feature = "npu-prefill")]
        let _active = shared.online().map(online::Online::enter);
        let mut arena = shared.lock()?;
        self.ensure(&mut arena, 1 + room.min(draft).min(7))?;
        // Reserve once per session, only for speculative requests. The
        // original two-bank path remains available under memory pressure.
        if shared.prefix_enabled && draft.min(room) > 0 && self.graph.prefix1.is_none() {
            let bytes = prefix_bytes(shared.shape);
            if (shared.available)()
                .is_some_and(|free| free >= RESERVE + arena.cache.uncommitted_bytes() + bytes)
                && arena.charge(bytes, shared.available).is_ok()
            {
                self.graph.prefix1 = Some(vec![Gdp::default(); 40]);
            }
        }
        // Optional copy rows must never trigger an extra KV chunk allocation.
        let room = room.min(self.reserved - self.tokens.len() - 1);
        // Retained journal and projection buffers live until session drop.
        // A tight arena can still verify the original eight rows.
        let mut room = room.min(draft.max(7));
        while room > 7 {
            // Charge in 16-position increments. A session may grow its
            // high-water mark but never pay for the same buffers twice.
            let bytes = WIDE_SESSION * (room - 7).div_ceil(16) as u64
                + if shared.batch <= 8 {
                    crate::graph::STAGE_BYTES as u64
                } else {
                    0
                };
            if bytes <= self.wide_charge {
                break;
            }
            if arena
                .charge(bytes - self.wide_charge, shared.available)
                .is_ok()
            {
                self.wide_charge = bytes;
                break;
            }
            room = [103, 87, 71, 55, 39, 23, 7]
                .into_iter()
                .find(|&n| n < room)
                .unwrap();
        }
        let cache = &mut arena.cache;
        // The first MTP proposal precedes the decode trunk, so the previous
        // forward may still have left the prefill flag set.
        self.graph.stats.prefilling = false;
        // MTP drafts one row at a time. Confidence gates and fused tails
        // can change the actual verify width in either direction.
        let propose = || {
            self.propose_with_tail(
                cache,
                token,
                proposal,
                (room, draft),
                |_, _| Ok(true),
                (tail, allow),
            )
        };
        let proposed = if copy.is_empty() && draft > 0 {
            shared.decode_pool(1).install(propose)?
        } else {
            propose()?
        };
        // VTCM proposals can populate `mtp` but never pay for a sequential attempt.
        let ran_mtp = proposed.attempts != 0;
        let (extra, rows) = shared
            .verify_pool(proposed.tokens.len())
            .install(|| self.verify_burst(cache, copy, proposed))?;
        Ok((extra, rows, ran_mtp))
    }
    /// Generate only draft IDs. No proposal KV survives this call.
    pub fn batch_draft(&mut self, anchor: u32, depth: usize) -> Result<Vec<u32>> {
        self.check(&[anchor])?;
        let shared = self.shared();
        let room = depth.min(7).min(self.ctx - self.tokens.len() - 1);
        if room == 0 || !shared.mtp_enabled {
            return Ok(vec![anchor]);
        }
        let mut arena = shared.lock()?;
        self.ensure(&mut arena, room + 1)?;
        self.graph.stats.prefilling = false;
        let cache = &mut arena.cache;
        shared
            .decode_pool(1)
            .install(|| self.propose(cache, anchor, &[], room))
    }
    fn propose(
        &mut self,
        cache: &mut Cache,
        token: u32,
        copy: &[u32],
        room: usize,
    ) -> Result<Vec<u32>> {
        let result = self
            .propose_with_tail(
                cache,
                token,
                (copy, false),
                (room, self.depth.min(self.graph.shared.mtp_max)),
                |_, _| Ok(true),
                (|_, _| (Vec::new(), false), |_, _, _| true),
            )
            .map(|draft| draft.tokens);
        // Fleet proposals have no local commit transaction.
        self.truncate(self.tokens.len());
        result
    }
    fn propose_with_tail(
        &mut self,
        cache: &mut Cache,
        token: u32,
        proposal: (&[u32], bool),
        (room, draft): (usize, usize),
        mut prepare_embedding: impl FnMut(&mut Graph, u32) -> Result<bool>,
        (tail, mut allow): (
            impl FnOnce(&[u32], usize) -> (Vec<u32>, bool),
            impl FnMut(u32, f64, usize) -> bool,
        ),
    ) -> Result<DraftProposal> {
        let base = self.tokens.len();
        let mut t = Vec::with_capacity(1 + room);
        t.push(token);
        let (copy, mut episodic) = proposal;
        let mut mtp = 0;
        let mut attempts = 0;
        let mut confidence = [0.; 7];
        if !copy.is_empty() {
            t.extend_from_slice(&copy[..copy.len().min(room)])
        } else if self.graph.shared.mtp_enabled && room > 0 && draft > 0 && !self.last.is_empty() {
            #[cfg(feature = "npu-prefill")]
            if let Some(d) = self
                .graph
                .shared
                .drafter
                .as_ref()
                .filter(|d| !d.auto || self.pending_edges.is_some())
            {
                let start = std::time::Instant::now();
                if let Some(ids) = d.propose(
                    self.graph.shared.hmx.as_ref(),
                    &self.draft_id,
                    base,
                    token,
                    &self.last,
                    room.min(draft),
                ) {
                    let elapsed = start.elapsed();
                    self.graph.stats.draft += elapsed;
                    self.graph.stats.vtcm_steps += ids.len() as u64;
                    for i in 0..ids.len() {
                        self.control.attempt(
                            i,
                            elapsed.as_secs_f64() * 1000. / ids.len() as f64,
                            true,
                        );
                    }
                    t.extend_from_slice(&ids);
                    if let Err(e) = self
                        .check(&t)
                        .and_then(|_| crate::graph::check_cancel(self.graph.cancel.as_deref()))
                    {
                        self.truncate(base);
                        return Err(e);
                    }
                    // No native MTP anchor was run. Teach all committed inputs
                    // so a missing seed or a lost accelerator can resume on CPU.
                    return Ok(DraftProposal {
                        tokens: t,
                        mtp: ids.len(),
                        attempts: 0,
                        episodic: false,
                        confidence,
                        verify_start: std::time::Instant::now(),
                    });
                }
            }
            let mut h = Vec::new();
            let mut chain = 1.;
            let result = (|| -> Result<()> {
                let mut survival = 1.;
                for (i, prob) in confidence.iter_mut().enumerate().take(room.min(draft)) {
                    if !prepare_embedding(&mut self.graph, *t.last().unwrap())? {
                        break;
                    }
                    let paid = std::time::Instant::now();
                    attempts += 1;
                    let start = self.detailed_stats().then(std::time::Instant::now);
                    let prev = if h.is_empty() {
                        std::slice::from_ref(Self::draft_seed(&self.last, &self.last_mtp))
                    } else {
                        &h[..]
                    };
                    h = self.graph.mtp(cache, &t[t.len() - 1..], prev, true)?;
                    if let Some(start) = start {
                        self.graph.stats.draft += start.elapsed();
                    }
                    let subset = self.adaptive.is_some() || self.graph.shared.screen.is_some();
                    let (best, mass) = if subset {
                        let start = std::time::Instant::now();
                        let head = &self.graph.shared.plan.root.m["output"];
                        let result = if let Some(list) = &mut self.adaptive {
                            self.graph.stats.mtp_draft_vocab_rows += list.rows() as u64;
                            list.argmax_subset(head, &h[0])?
                        } else {
                            let mut screen = self
                                .graph
                                .shared
                                .screen
                                .as_ref()
                                .unwrap()
                                .lock()
                                .map_err(|_| "poisoned MTP screen")?;
                            let (id, mass) = screen.winner(head, &h[0])?;
                            self.graph.stats.mtp_draft_vocab_rows += screen.len() as u64;
                            let map = self.graph.shared.plan.latin.as_ref();
                            (map.map_or(id, |m| m.ids()[id as usize]), mass)
                        };
                        self.graph.stats.head += start.elapsed();
                        result
                    } else {
                        let row = self.head(&h, true)?.pop().unwrap();
                        let result = draft_winner(&row);
                        self.draft_logits.recycle(row);
                        self.graph.stats.mtp_draft_vocab_rows += self
                            .graph
                            .shared
                            .plan
                            .latin
                            .as_ref()
                            .map_or(self.draft_vocab, |m| m.prefix(self.draft_vocab).len())
                            as u64;
                        result
                    };
                    let p = 1. / mass;
                    *prob = f64::from(p);
                    survival *= self.control.calibrated(i, *prob);
                    let passed = match (self.draft_conf, subset) {
                        (Some(threshold), false) => confident(&mut chain, mass, threshold),
                        (Some(threshold), true) => {
                            chain *= p;
                            i == 0 || chain >= threshold
                        }
                        (None, _) => {
                            chain *= p;
                            (!subset || (chain >= 0.20 && (i == 0 || p >= 0.30)))
                                && self.control.worth_verifying(i, survival)
                        }
                    };
                    let passed = passed && allow(best, *prob, room.min(draft));
                    let elapsed = paid.elapsed();
                    self.graph.stats.draft_time += elapsed;
                    self.control
                        .attempt(i, elapsed.as_secs_f64() * 1000., passed);
                    self.graph.stats.attempted[i] += 1;
                    self.graph.stats.vetoed[i] += u64::from(!passed);
                    if !passed {
                        break;
                    }
                    t.push(best);
                }
                Ok(())
            })();
            if let Err(e) = result {
                self.truncate(base);
                return Err(e);
            }
            // MTP trails target by one. Only the anchor used verified hidden
            // input, so retain exactly (base - 1) + 1 rows provisionally.
            self.graph.kv[40].truncate(self.graph.s, base);
            mtp = t.len() - 1;
            // A copied row only pays off if the whole neural prefix survives.
            // A low-confidence stop also vetoes extending a shorter prefix.
            if mtp == draft && mtp > 0 && mtp < room && chain >= 0.65 {
                let cap = (room - mtp).min(4);
                let (suffix, ep) = tail(&t, cap);
                episodic = ep;
                let mut count = suffix.len().min(cap);
                if !episodic {
                    // Keep strong SAM as the first choice. For fused rows the
                    // neural prefix must survive even for a perfect copy.
                    let survival = f64::from(chain);
                    let mut expected = 1. + mtp as f64 * survival;
                    for i in 0..count {
                        if !self.control.profitable(mtp + i, expected, survival) {
                            count = i;
                            break;
                        }
                        expected += survival;
                    }
                }
                t.extend_from_slice(&suffix[..count]);
            }
        }

        let verify_start = std::time::Instant::now();
        if let Err(e) = self
            .check(&t)
            .and_then(|_| crate::graph::check_cancel(self.graph.cancel.as_deref()))
        {
            self.truncate(base);
            return Err(e);
        }
        Ok(DraftProposal {
            tokens: t,
            mtp,
            attempts,
            episodic,
            confidence,
            verify_start,
        })
    }
    fn verify_burst(
        &mut self,
        cache: &mut Cache,
        copy: &[u32],
        proposed: DraftProposal,
    ) -> Result<(Vec<u32>, Batch)> {
        let base = self.tokens.len();
        let DraftProposal {
            tokens: mut t,
            mtp,
            attempts,
            episodic,
            confidence,
            verify_start,
        } = proposed;
        #[cfg(feature = "npu-prefill")]
        self.flush_edges(usize::MAX);
        let mut journal = self.window.take().map(|w| w.journal).unwrap_or_default();
        journal.resize_with(40, Vec::new);
        let misses = self.graph.stats.decode_misses;
        self.graph.stats.verify_union = Some(0);
        self.graph.stats.pruned = false;
        self.graph.stats.union_budget = if copy.is_empty() && !episodic && t.len() <= 16 {
            self.graph.stats.governor.budget()
        } else {
            0
        };
        let verified = self
            .graph
            .trunk(
                cache,
                &t,
                &mut self.scratch,
                &mut journal,
                Some(&self.bank),
                TrunkMode::Decode,
            )
            .and_then(|h| {
                // The first MoE runs before the first DSA append. Only blocks
                // 0..3 have advanced beyond the gated prefix. Replay those GDP
                // journals from the immutable bank even on full acceptance.
                if h.hidden.len() < t.len() {
                    t.truncate(h.hidden.len());
                    self.truncate(base + t.len());
                    replay(
                        &self.graph.shared.plan,
                        self.graph.s,
                        &mut self.scratch[..3],
                        &self.bank,
                        &journal,
                        &mut self.graph.gdp_buffers,
                        0..t.len(),
                        #[cfg(feature = "npu-prefill")]
                        self.graph.shared.hmx.as_ref(),
                        #[cfg(feature = "npu-prefill")]
                        &mut self.graph.stats,
                    )?;
                }
                let rows = self.project_head(
                    &h.hidden,
                    false,
                    if self.early_drop { &t[1..] } else { &[] },
                )?;
                crate::graph::check_cancel(self.graph.cancel.as_deref())?;
                Ok((rows, h))
            });
        self.graph.stats.union_budget = 0;
        let union = self.graph.stats.verify_union.take().unwrap();
        let delta_misses = self.graph.stats.decode_misses - misses;
        let (mut rows, h) = match verified {
            Ok(v) => v,
            Err(e) => {
                self.truncate(base);
                return Err(e);
            }
        };
        #[cfg(test)]
        if let Some(trace) = &mut self.trace {
            trace.extend_from_slice(&h.hidden);
        }
        let stats = &mut self.graph.stats;
        let mtp = mtp.min(t.len() - 1);
        stats.record_verify(t.len(), union, delta_misses);
        let mut rejected = None;
        let keep = 1 + t[1..]
            .iter()
            .zip(&rows)
            .take_while(|(id, row)| {
                let target = winner(row);
                if **id != target {
                    rejected = Some(target);
                    false
                } else {
                    true
                }
            })
            .count();
        if self.graph.stats.pruned {
            self.graph.stats.governor.commit(keep);
        }
        let elapsed = verify_start.elapsed();
        self.graph.stats.verify_time += elapsed;
        let verify_ms = elapsed.as_secs_f64() * 1000.;
        self.counts.0 += (t.len() - 1) as u64;
        self.counts.1 += (keep - 1) as u64;
        if copy.is_empty() {
            let stats = &mut self.graph.stats;
            if stats.detail {
                for i in 1..=mtp {
                    stats.proposals[i - 1] += 1;
                    stats.verified[i - 1] += u64::from(i <= keep);
                    stats.accepts[i - 1] += u64::from(i < keep);
                }
                stats.first_reject_outside_draft_vocab += u64::from(
                    keep <= mtp
                        && rejected.is_some_and(|v| {
                            self.adaptive
                                .as_ref()
                                .map_or(v as usize >= self.draft_vocab, |list| !list.contains(v))
                        }),
                );
            }
            stats.drafted += mtp as u64;
            stats.accepted += (keep - 1).min(mtp) as u64;
            if !episodic {
                stats.fused_mtp_sam_drafts += (t.len() - 1 - mtp) as u64;
                stats.fused_mtp_sam_accepted += (keep - 1).saturating_sub(mtp) as u64;
            }
        }
        if episodic {
            self.graph.stats.episodic_drafts += (t.len() - 1 - mtp) as u64;
            self.graph.stats.episodic_accepted += (keep - 1).saturating_sub(mtp) as u64;
        }
        if keep < t.len() {
            let start = std::time::Instant::now();
            self.truncate(base + keep);
            if let Err(e) = self.select_prefix(&journal, keep) {
                self.truncate(base);
                return Err(e);
            }
            if keep <= mtp {
                self.control.replay(start.elapsed().as_secs_f64() * 1000.);
            }
        }
        // A full accept only swaps bank ownership. Keep the original available
        // until the server has checked stop strings, EOS and its output limit.
        std::mem::swap(&mut self.bank, &mut self.scratch);
        let previous = self.last.clone();
        let previous_mtp = self.last_mtp.clone();
        if let Err(e) = crate::graph::check_cancel(self.graph.cancel.as_deref())
            .and_then(|_| {
                self.commit_rows(
                    cache,
                    &t[..keep],
                    &h.hidden,
                    h.mtp.as_deref(),
                    attempts > 0,
                    None,
                )
            })
            .and_then(|_| crate::graph::check_cancel(self.graph.cancel.as_deref()))
        {
            self.last = previous;
            self.last_mtp = previous_mtp;
            std::mem::swap(&mut self.bank, &mut self.scratch);
            self.truncate(base);
            return Err(e);
        }
        if let Some(list) = &mut self.adaptive {
            if episodic {
                list.observe(&t[1 + mtp..]);
            }
            list.observe(&t[..keep]);
            for row in &rows[..keep] {
                list.learn(row);
            }
        }
        if copy.len() > 7 && !episodic && t.len() >= 8 {
            self.control.observe_copy(t.len() - 1, keep - 1);
        }
        self.control
            .observe(t.len(), verify_ms, &confidence[..mtp], (keep - 1).min(mtp));
        self.control.observe_residency(delta_misses, union);
        #[cfg(feature = "npu-prefill")]
        if let Some(edges) = &mut self.pending_edges {
            for ((edge, &seed), row) in edges.iter_mut().zip(&t[..keep]).zip(&rows) {
                online::capture(edge, seed, row);
            }
        }
        self.window = Some(Window {
            rejection: rejected.map(|target| (t[keep], target)),
            base,
            journal,
            hidden: h,
            previous,
            previous_mtp,
        });
        for row in rows.drain(keep..) {
            self.logits.recycle(row);
        }
        t.truncate(keep);
        t.remove(0);
        Ok((t, rows))
    }
    // Build a proper, nonempty prefix in scratch, leaving S0 in bank.
    fn select_prefix(&mut self, journal: &Journal, keep: usize) -> Result<()> {
        let (base, start) = match &mut self.graph.prefix1 {
            Some(seed) if keep == 1 => {
                std::mem::swap(&mut self.scratch, seed);
                return Ok(());
            }
            Some(seed) => (&*seed, 1),
            None => (&self.bank, 0),
        };
        replay(
            &self.graph.shared.plan,
            self.graph.s,
            &mut self.scratch,
            base,
            journal,
            &mut self.graph.gdp_buffers,
            start..keep,
            #[cfg(feature = "npu-prefill")]
            self.graph.shared.hmx.as_ref(),
            #[cfg(feature = "npu-prefill")]
            &mut self.graph.stats,
        )
    }
    pub fn rewind(&mut self, keep: usize) -> Result<()> {
        self.shared().pool.install(|| self.rewind_inner(keep))
    }
    fn rewind_inner(&mut self, keep: usize) -> Result<()> {
        #[cfg(feature = "npu-prefill")]
        if self
            .window
            .as_ref()
            .is_some_and(|w| keep <= self.tokens.len() - w.base)
        {
            self.flush_edges(keep);
        }
        let w = self.window.take().ok_or("no provisional Nano burst")?;
        if keep > self.tokens.len() - w.base {
            return Err("invalid burst length".into());
        }
        if keep == self.tokens.len() - w.base {
            return Ok(());
        }
        self.graph.stats.committed = self
            .graph
            .stats
            .committed
            .saturating_sub((self.tokens.len() - w.base - keep) as u64);
        self.truncate(w.base + keep);
        if let Some(list) = &mut self.adaptive {
            list.reset(&self.tokens);
        }
        if keep == 0 {
            std::mem::swap(&mut self.bank, &mut self.scratch);
            self.last = w.previous;
            self.last_mtp = w.previous_mtp;
            return Ok(());
        }
        // A shorter nonempty rewind implies the seed bank was never consumed.
        std::mem::swap(&mut self.bank, &mut self.scratch);
        // Leave committed S0 in bank if HVX replay returns an error.
        self.select_prefix(&w.journal, keep)?;
        std::mem::swap(&mut self.bank, &mut self.scratch);
        self.last.clone_from(&w.hidden.hidden[keep - 1]);
        if let Some(rows) = w.hidden.mtp {
            self.last_mtp.clone_from(&rows[keep - 1]);
        }
        Ok(())
    }
}

#[cfg(target_os = "macos")]
fn system_available() -> Option<u64> {
    sched::available_memory().ok()
}
#[cfg(not(target_os = "macos"))]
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
        if let Ok(mut arena) = self.graph.shared.lock() {
            let private = self.private_bytes();
            self.graph.kv.clear();
            arena.release(
                SESSION
                    + self.wide_charge
                    + private
                    + if self.graph.prefix1.is_some() {
                        prefix_bytes(self.graph.s)
                    } else {
                        0
                    },
                self.graph.shared.available,
            );
        }
    }
}

#[path = "mesh_fleet.rs"]
pub mod mesh_fleet;
#[cfg(any(test, feature = "testkit"))]
#[path = "mini.rs"]
pub(crate) mod mini;

#[cfg(all(test, feature = "testkit"))]
#[test]
fn coarse2_greedy_and_seeded_sampled_match_plain() {
    let bits = |row: &Row| row.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for sampled in [false, true] {
        let mut plain = mini::mini_engine();
        let mut spec = mini::mini_engine();
        // Soften the fixture's otherwise near-certain token zero so that
        // sampling exercises real disagreements and the default gate vetoes.
        for engine in [&mut plain, &mut spec] {
            let shared = Arc::get_mut(&mut engine.graph.shared).unwrap();
            let head = shared.plan.root.m.get_mut("output").unwrap();
            head.data.fill(0);
            for value in head.data[..2 * head.cols].as_chunks_mut::<2>().0 {
                value.copy_from_slice(&half::bf16::from_f32(0.01).to_le_bytes());
            }
        }
        let shared = Arc::get_mut(&mut spec.graph.shared).unwrap();
        // The miniature head is 16 x 32. Zero-pad only the proxy and
        // shortlist half the vocabulary. Exact dots keep the native width.
        let screen = crate::mtp_screen::Screen::new_coarse(&shared.plan.root.m["output"], 8);
        shared.mtp_max = depth::parse_max(None, screen.coarse()).unwrap();
        shared.screen = Some(Mutex::new(screen));
        spec.depth = shared.mtp_max;
        let prompt = [1, 3, 4, 6];
        let target = plain.prefill(&prompt).unwrap();
        assert_eq!(bits(&target), bits(&spec.prefill(&prompt).unwrap()));
        let mut token = winner(&target);
        let mut seed = 37u32;
        let mut rewinds = 0;
        for burst in 0..4 {
            // Exercise the default confidence veto, then force full probes
            // independently of measured latency to cover depth seven.
            spec.draft_conf = (burst != 0).then_some(0.);
            spec.control = Default::default();
            let (extra, rows) = spec.burst(token, &[], 7).unwrap();
            if burst == 0 {
                assert_eq!(spec.graph.stats.vetoed[0], 1);
            } else {
                assert!(spec.graph.stats.attempted[6] > 0);
                assert_eq!(extra.len(), 7);
            }
            for (i, row) in rows.iter().enumerate() {
                let reference = plain.decode(token).unwrap();
                assert_eq!(bits(row), bits(&reference));
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let choose = |logits: &Row| {
                    let best = winner(logits);
                    if !sampled {
                        return best;
                    }
                    let mass = |&v: &f32| (f64::from(v - logits[best as usize]) / 0.8).exp();
                    let mut left =
                        f64::from(seed) / 4294967296. * logits.iter().map(mass).sum::<f64>();
                    logits
                        .iter()
                        .position(|v| {
                            left -= mass(v);
                            left <= 0.
                        })
                        .unwrap() as u32
                };
                token = choose(&reference);
                assert_eq!(choose(row), token);
                if extra.get(i).is_some_and(|&id| id != token) {
                    assert!(sampled);
                    spec.rewind(i + 1).unwrap();
                    rewinds += 1;
                    break;
                }
            }
            assert_eq!(spec.tokens(), plain.tokens());
            assert!(spec.bank == plain.bank);
        }
        assert!(!sampled || rewinds > 0);
    }
}

#[cfg(all(test, feature = "testkit"))]
#[test]
fn resident_m2_floor_matches_plain_losslessly() {
    let bits = |row: &Row| row.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mut plain = mini::mini_engine();
    let mut spec = mini::mini_engine();
    let prompt = [1, 3, 4, 6];
    let target = plain.prefill(&prompt).unwrap();
    assert_eq!(bits(&target), bits(&spec.prefill(&prompt).unwrap()));
    let mut token = winner(&target);

    // Prime the controller so resident M=2 floor stays active during hard-prose streaks.
    spec.control.observe(1, 50., &[], 0);
    spec.control.observe_residency(0, 400);
    for i in 0..20 {
        spec.control.attempt(0, 4., i == 0);
        spec.control.observe(2, 56., &[0.6], usize::from(i < 11));
    }
    spec.draft_conf = Some(0.);
    assert!(spec.control.keep_m2_floor());
    assert_eq!(spec.control.next(3, 3), 1);

    for _ in 0..6 {
        let (extra, rows) = spec.burst(token, &[], 3).unwrap();
        assert!(!rows.is_empty() && extra.len() <= 3);
        for row in &rows {
            let reference = plain.decode(token).unwrap();
            assert_eq!(bits(row), bits(&reference));
            token = winner(&reference);
        }
        assert_eq!(spec.tokens(), plain.tokens());
        assert!(spec.bank == plain.bank);
    }
}
