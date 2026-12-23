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
