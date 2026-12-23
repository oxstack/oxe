use crate::{graph::*, Error};
use oxe_core::{
    memory::*,
    plan::PlanKey,
    receipt::*,
    tape::{HostFn, Span},
    Mode,
};
use std::collections::BTreeMap;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    Cpu,
    Gpu,
    Npu,
}
impl BackendKind {
    pub(crate) fn stage(self) -> Stage {
        match self {
            Self::Cpu => Stage::Cpu,
            Self::Gpu => Stage::Gpu,
            Self::Npu => Stage::Npu,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayoutId(pub u32);
/// Qualified synchronous whole-region callbacks with no fallback path.
/// The registrar guarantees the declared traffic on every successful
/// return. Kernels that cannot guarantee this must not be registered.
#[derive(Clone)]
pub struct Candidate {
    pub op: MacroOp,
    pub tensor: Tensor,
    pub mode: Mode,
    pub reduction: Reduction,
    pub backend: BackendKind,
    pub layout: LayoutId,
    pub kernel: KernelId,
    pub run: HostFn,
    pub scratch: u64,
    pub cost: u64,
    pub tile_rows: std::num::NonZeroU32,
    pub copied_bytes: u64,
}
pub struct Binding {
    pub backend: BackendKind,
    pub layout: LayoutId,
    pub kernel: KernelId,
    pub operands: Span,
    pub scratch_span: Span,
    pub bounds_id: u32,
    pub(crate) run: HostFn,
    pub(crate) rows: u32,
    pub(crate) tiles: u32,
    pub(crate) copied_bytes: u64,
}
pub struct PhysicalPlan {
    pub(crate) bindings: Vec<Binding>,
    pub(crate) mode: Mode,
    pub(crate) key: PlanKey,
    pub(crate) peak: u64,
}
impl PhysicalPlan {
    pub fn bindings(&self) -> &[Binding] {
        &self.bindings
    }
    pub fn peak(&self) -> u64 {
        self.peak
    }
    pub fn key(&self) -> PlanKey {
        self.key
    }
}
fn lease(id: u64, bytes: u64, pool: PoolKind) -> Request {
    Request {
        backing: BackingId(id),
        bytes,
        domain: MemoryDomain::HostRam,
        pool,
        priority: None,
    }
}
/// One contiguous arena, persistent state slots and one shared scratch
/// interval. All pilot registrations must use the same row-major ABI.
pub fn bind(
    graph: &SemanticGraph,
    identity: PlanKey,
    catalog: &[Candidate],
    ceiling: u64,
) -> Result<PhysicalPlan, Error> {
    graph.validate()?;
    if catalog.len() > LIMIT {
        return Err(Error::Coverage);
    }
    let mut broker = MemoryBroker::new(ceiling, LIMIT + 2);
    let mut slots = BTreeMap::new();
    for r in &graph.regions {
        if let std::collections::btree_map::Entry::Vacant(e) = slots.entry(r.reads.id) {
            let len = r.tensor.bytes()?;
            e.insert(Span {
                offset: broker.charged(),
                len,
            });
            broker
                .admit(&[lease(r.reads.id.into(), len, PoolKind::Stages)])
                .map_err(|_| Error::Budget)?;
        }
    }
    let offset = broker.charged();
    if offset > isize::MAX as u64 {
        return Err(Error::Budget);
    }
    let mut peak = offset;
    let mut bindings = vec![];
    let mut domain = vec![];
    let mut entries = vec![];
    let mut selected = vec![];
    let mut hash = blake3::Hasher::new_derive_key("oxe.ir.plan.v1");
    hash.update(&identity.0).update(&[graph.mode as u8]);
    for (i, r) in graph.regions.iter().enumerate() {
        let rows = r.tensor.rows;
        let interval = Interval {
            class: Class {
                format: r.tensor.dtype as u32,
                stride_align: 1,
                feature_mask: r.tensor.width.into(),
                tier: i as u16,
            },
            first: rows,
            last: rows,
        };
        domain.push(interval);
        // Source entries from registrations independently of the requested
        // row count. Never widen a registered bucket to fit the graph.
        let qualified = |c: &&Candidate| {
            c.op == r.op
                && c.tensor.dtype == r.tensor.dtype
                && c.tensor.width == r.tensor.width
                && c.mode == graph.mode
                && c.reduction == r.reduction
                && c.layout == LayoutId(1)
                && c.tensor.rows == rows
                && rows.is_multiple_of(c.tile_rows.get())
        };
        let mut matches = catalog.iter().filter(qualified).peekable();
        if matches.peek().is_none() {
            continue;
        }
        let c = matches
            .filter(|c| {
                broker.effective_surplus(c.scratch) >= 0 && c.scratch <= isize::MAX as u64 - offset
            })
            .min_by_key(|c| (c.cost, c.scratch, c.kernel.0))
            .ok_or(Error::Budget)?;
        entries.push(Entry {
            interval: Interval {
                class: interval.class,
                first: c.tensor.rows,
                last: c.tensor.rows,
            },
            route: Route {
                kernel: c.kernel,
                tail: c.kernel,
                tile_rows: c.tile_rows,
                backend: c.backend.stage(),
                requires_store: false,
                slots: 0,
            },
        });
        selected.push(c);
    }
    let table = CoverageTable::verify_coverage(&domain, entries).map_err(|_| Error::Coverage)?;
    for (i, (r, c)) in graph.regions.iter().zip(selected).enumerate() {
        let rows = r.tensor.rows;
        let route = table.lookup(domain[i].class, rows).ok_or(Error::Coverage)?;
        if c.scratch > 0 {
            let ids = broker
                .admit(&[lease(u64::MAX, c.scratch, PoolKind::Scratch)])
                .map_err(|_| Error::Budget)?;
            peak = peak.max(broker.charged());
            broker.retire_fence(ids[0]).map_err(|_| Error::Budget)?;
        }
        hash.update(&r.op.encoding().to_le_bytes());
        hash.update(&[r.tensor.dtype as u8, r.reduction as u8, c.backend as u8]);
        for word in [
            r.tensor.width,
            rows,
            r.reads.id.into(),
            r.reads.version,
            c.layout.0,
            route.kernel.0.get(),
            route.tile_rows.get(),
            r.after.len() as u32,
        ] {
            hash.update(&word.to_le_bytes());
        }
        for &dep in &r.after {
            hash.update(&(dep as u32).to_le_bytes());
        }
        hash.update(&c.scratch.to_le_bytes())
            .update(&c.copied_bytes.to_le_bytes());
        bindings.push(Binding {
            backend: c.backend,
            layout: c.layout,
            kernel: route.kernel,
            operands: slots[&r.reads.id],
            scratch_span: Span {
                offset,
                len: c.scratch,
            },
            bounds_id: i as u32,
            run: c.run,
            rows,
            tiles: rows / route.tile_rows,
            copied_bytes: c.copied_bytes,
        });
    }
    Ok(PhysicalPlan {
        bindings,
        mode: graph.mode,
        key: PlanKey(*hash.finalize().as_bytes()),
        peak,
    })
}
