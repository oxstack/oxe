//! A domain is specified independently of registered kernels. Intervals
//! are inclusive in shape, with exact matching on the other dimensions.
use crate::Mode;
use std::num::NonZeroU32;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelId(pub NonZeroU32);
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Cpu,
    Gpu,
    Npu,
    CpmStore,
    Scalar,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fallback {
    ActiveLimit,
    Compact,
    MissingStore,
    Slots,
    Scalar,
    Unqualified,
    Incomplete,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Class {
    pub format: u32,
    pub stride_align: u32,
    pub feature_mask: u64,
    pub tier: u16,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Interval {
    pub class: Class,
    pub first: u32,
    pub last: u32,
}
#[derive(Debug, Clone, Copy)]
pub struct Route {
    pub kernel: KernelId,
    pub tail: KernelId,
    pub tile_rows: NonZeroU32,
    pub backend: Stage,
    pub requires_store: bool,
    pub slots: u32,
}
#[derive(Debug, Clone, Copy)]
pub struct Entry {
    pub interval: Interval,
    pub route: Route,
}
pub struct CoverageTable {
    entries: Vec<Entry>,
}
#[derive(Debug, PartialEq, Eq)]
pub enum CoverageError {
    InvalidDomain,
    InvalidRoute,
    GapOrOverlap,
}

impl CoverageTable {
    /// Only qualified registrations belong here. Reject gaps, ambiguous
    /// overlaps, extra classes and routes that extend outside admission.
    pub fn verify_coverage(
        domain: &[Interval],
        mut entries: Vec<Entry>,
    ) -> Result<Self, CoverageError> {
        use CoverageError::*;
        let mut ranges = domain.to_vec();
        ranges.sort_unstable();
        if ranges.is_empty()
            || ranges
                .windows(2)
                .any(|w| w[0].class == w[1].class && w[0].last >= w[1].first)
        {
            return Err(InvalidDomain);
        }
        entries.sort_unstable_by_key(|e| e.interval);
        let mut it = entries.iter();
        for range in ranges {
            if range.first == 0
                || range.first > range.last
                || !range.class.stride_align.is_power_of_two()
            {
                return Err(InvalidDomain);
            }
            let mut first = range.first;
            loop {
                let e = it.next().ok_or(GapOrOverlap)?;
                let r = e.interval;
                if r.class != range.class
                    || r.first != first
                    || r.last < first
                    || r.last > range.last
                {
                    return Err(GapOrOverlap);
                }
                if !matches!(e.route.backend, Stage::Cpu | Stage::Gpu | Stage::Npu) {
                    return Err(InvalidRoute);
                }
                if r.last == range.last {
                    break;
                }
                first = r.last + 1;
            }
        }
        if it.next().is_some() {
            return Err(GapOrOverlap);
        }
        Ok(Self { entries })
    }
    pub fn lookup(&self, class: Class, shape_bucket: u32) -> Option<Route> {
        let i = self
            .entries
            .partition_point(|e| (e.interval.class, e.interval.last) < (class, shape_bucket));
        let e = self.entries.get(i)?;
        (e.interval.class == class && e.interval.first <= shape_bucket).then_some(e.route)
    }
}

#[derive(Debug)]
pub struct RouteReceipt<'a> {
    pub kernel_ids: &'a [KernelId],
    pub useful_rows: u64,
    /// Extra rows executed in the final tile.
    pub padded_rows: u64,
    pub tile_count: u64,
    pub mapped_bytes: u64,
    pub copied_bytes: u64,
    pub rpc_count: u64,
    pub scalar_fallbacks: u64,
    pub mode: Mode,
    pub backend_stages: &'a [Stage],
    pub fallback_reason: Option<Fallback>,
    pub compact: bool,
    pub available_slots: u32,
}
impl RouteReceipt<'_> {
    /// Check physical evidence against the independently selected plan.
    /// Kernel IDs list the full-tile kernel (if used), then the tail (if used).
    pub fn check(
        &self,
        table: &CoverageTable,
        class: Class,
        active: u32,
        mode: Mode,
    ) -> Result<(), Fallback> {
        use Fallback::*;
        if let Some(reason) = self.fallback_reason {
            return Err(reason);
        }
        if self.scalar_fallbacks != 0 || self.backend_stages.contains(&Stage::Scalar) {
            return Err(Scalar);
        }
        if self.compact {
            return Err(Compact);
        }
        let r = table.lookup(class, active).ok_or(ActiveLimit)?;
        if self.available_slots < r.slots {
            return Err(Slots);
        }
        if r.requires_store && !self.backend_stages.contains(&Stage::CpmStore) {
            return Err(MissingStore);
        }
        let rows = u64::from(active);
        let tile = u64::from(r.tile_rows.get());
        let tiles = rows.div_ceil(tile);
        if self.mode != mode
            || self.useful_rows != rows
            || self.tile_count != tiles
            || self.padded_rows != tiles * tile - rows
            || self.backend_stages
                != &[r.backend, Stage::CpmStore][..1 + usize::from(r.requires_store)]
        {
            return Err(Incomplete);
        }
        let expected = [
            (rows >= tile).then_some(r.kernel),
            (!rows.is_multiple_of(tile)).then_some(r.tail),
        ];
        if !self
            .kernel_ids
            .iter()
            .copied()
            .eq(expected.into_iter().flatten())
        {
            return Err(Unqualified);
        }
        Ok(())
    }
    pub fn assert_zero_fallbacks(
        &self,
        table: &CoverageTable,
        class: Class,
        active: u32,
        mode: Mode,
    ) {
        self.check(table, class, active, mode)
            .unwrap_or_else(|e| panic!("route qualification failed: {e:?}"))
    }
}

/// Disjoint wall-clock buckets. Simultaneous work earns one overlap credit.
/// Missing instrumentation stays unexplained.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct CriticalPathLedger {
    pub wall_ns: u64,
    pub cpu_only_ns: u64,
    pub dsp_only_ns: u64,
    pub gpu_only_ns: u64,
    pub storage_only_ns: u64,
    pub concurrent_overlap_ns: u64,
    pub sync_bubble_ns: u64,
    pub page_faults_minor: u64,
    pub page_faults_major: u64,
}

impl CriticalPathLedger {
    pub const MAX_UNEXPLAINED_PCT: f64 = 0.5;
    fn total(&self) -> u128 {
        [
            self.cpu_only_ns,
            self.dsp_only_ns,
            self.gpu_only_ns,
            self.storage_only_ns,
            self.concurrent_overlap_ns,
            self.sync_bubble_ns,
        ]
        .into_iter()
        .map(u128::from)
        .sum()
    }
    pub fn accounted_ns(&self) -> u64 {
        self.total().try_into().unwrap_or(u64::MAX)
    }
    pub fn unexplained_ns(&self) -> u64 {
        self.wall_ns.saturating_sub(self.accounted_ns())
    }
    pub fn unexplained_pct(&self) -> f64 {
        100. * self.unexplained_ns() as f64 / self.wall_ns.max(1) as f64
    }
    pub fn overcounted(&self) -> bool {
        self.total() > u128::from(self.wall_ns)
    }
    pub fn meets_accounting_gate(&self, max_pct: f64) -> bool {
        self.wall_ns > 0
            && !self.overcounted()
            && if max_pct == Self::MAX_UNEXPLAINED_PCT {
                u128::from(self.unexplained_ns()) * 200 < u128::from(self.wall_ns)
            } else {
                max_pct.is_finite() && self.unexplained_pct() < max_pct
            }
    }
}

/// Aggregate and individual phase measurements use the same wire format.
#[derive(Debug, Default, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RunReceipt {
    pub ledger: CriticalPathLedger,
    pub phases: Vec<PhaseCost>,
}
#[derive(Debug, Default, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct PhaseCost {
    pub ledger: CriticalPathLedger,
}

#[derive(Clone, Copy)]
pub struct RequestClock {
    start: std::time::Instant,
    faults: (u64, u64),
}
fn process_faults() -> (u64, u64) {
    #[cfg(unix)]
    {
        use nix::sys::resource::{getrusage, UsageWho};
        if let Ok(u) = getrusage(UsageWho::RUSAGE_SELF) {
            return (
                u.minor_page_faults().max(0) as u64,
                u.major_page_faults().max(0) as u64,
            );
        }
    }
    (0, 0)
}
impl RequestClock {
    pub fn start() -> Self {
        Self {
            start: std::time::Instant::now(),
            faults: process_faults(),
        }
    }
    /// Process counters include other requests executing concurrently.
    pub fn finish(self) -> CriticalPathLedger {
        let wall_ns = self
            .start
            .elapsed()
            .as_nanos()
            .try_into()
            .unwrap_or(u64::MAX);
        let (minor, major) = process_faults();
        CriticalPathLedger {
            wall_ns,
            page_faults_minor: minor.saturating_sub(self.faults.0),
            page_faults_major: major.saturating_sub(self.faults.1),
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod accounting {
    #[test]
    fn exact_half_percent_near_u64_limit() {
        let mut l = CriticalPathLedger {
            wall_ns: 18_000_000_000_000_000_000,
            ..Default::default()
        };
        l.cpu_only_ns = l.wall_ns - l.wall_ns / 200;
        assert!(!l.meets_accounting_gate(0.5));
        l.cpu_only_ns += 1;
        assert!(l.meets_accounting_gate(0.5));
    }
    use super::*;
    #[test]
    fn exclusive_credit() {
        let mut l = CriticalPathLedger {
            wall_ns: 1000,
            cpu_only_ns: 496,
            concurrent_overlap_ns: 500,
            ..Default::default()
        };
        assert_eq!(l.accounted_ns(), 996);
        assert!(l.meets_accounting_gate(0.5));
        l.cpu_only_ns -= 1;
        assert_eq!(l.unexplained_pct(), 0.5);
        assert!(!l.meets_accounting_gate(0.5));
        l.gpu_only_ns = u64::MAX;
        assert_eq!(l.accounted_ns(), u64::MAX);
        assert_eq!(l.unexplained_ns(), 0);
        l.wall_ns = u64::MAX;
        assert!(!l.meets_accounting_gate(0.5));
    }
    #[test]
    fn stable_wire() {
        let r: RunReceipt = serde_json::from_str(r#"{"phases":[{}]}"#).unwrap();
        assert_eq!(r.phases[0].ledger, r.ledger);
        assert_eq!(
            serde_json::to_string(&r.ledger).unwrap(),
            r#"{"wall_ns":0,"cpu_only_ns":0,"dsp_only_ns":0,"gpu_only_ns":0,"storage_only_ns":0,"concurrent_overlap_ns":0,"sync_bubble_ns":0,"page_faults_minor":0,"page_faults_major":0}"#
        );
    }
}

/// Mutually exclusive wall-clock spans. Device occupancy is a separate axis.
#[derive(Clone, Copy, Default, Debug, serde::Serialize, PartialEq, Eq)]
pub struct StepPhases {
    pub weight_read: u64,
    pub attn: u64,
    pub moe_route: u64,
    pub moe_ffn: u64,
    pub lm_head: u64,
    pub draft: u64,
    pub dispatch: u64,
    pub sync: u64,
}
impl StepPhases {
    pub fn ledger(self, wall_ns: u64) -> CriticalPathLedger {
        let compute = [
            self.attn,
            self.moe_route,
            self.moe_ffn,
            self.lm_head,
            self.draft,
            self.dispatch,
        ]
        .into_iter()
        .fold(0u64, u64::saturating_add);
        CriticalPathLedger {
            wall_ns,
            cpu_only_ns: compute,
            storage_only_ns: self.weight_read,
            sync_bubble_ns: self.sync,
            ..Default::default()
        }
    }
}
