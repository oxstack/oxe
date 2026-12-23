use crate::{plan::PhysicalPlan, Error};
use oxe_core::{
    plan::PlanKey,
    receipt::*,
    tape::{ExecutableTape, Span, TapeBuilder, TapeStep},
    Mode,
};
pub struct Program {
    tape: ExecutableTape,
    ids: Vec<KernelId>,
    stages: Vec<Stage>,
    rows: u64,
    tiles: u64,
    copied: u64,
    mode: Mode,
    pub peak: u64,
    pub key: PlanKey,
}
impl Program {
    pub fn tape(&self) -> &ExecutableTape {
        &self.tape
    }
    /// All steps are synchronous and mandatory. A failed step aborts
    /// replay and can never produce a success receipt.
    pub fn replay(&self, arena: &mut [u8]) -> Result<RouteReceipt<'_>, Error> {
        self.tape.execute(arena)?;
        Ok(RouteReceipt {
            kernel_ids: &self.ids,
            useful_rows: self.rows,
            padded_rows: 0,
            tile_count: self.tiles,
            mapped_bytes: 0,
            copied_bytes: self.copied,
            rpc_count: 0,
            scalar_fallbacks: 0,
            mode: self.mode,
            backend_stages: &self.stages,
            fallback_reason: None,
            compact: false,
            available_slots: 0,
        })
    }
}
pub fn compile_to_tape(plan: PhysicalPlan) -> Result<Program, Error> {
    let bounds: Vec<_> = plan
        .bindings
        .iter()
        .map(|b| Span {
            offset: b.operands.offset,
            len: b.scratch_span.offset + b.scratch_span.len - b.operands.offset,
        })
        .collect();
    let mut builder = TapeBuilder::new(&bounds, LIMIT_STEPS);
    let mut ids = vec![];
    let mut stages = vec![];
    let mut rows = 0;
    let mut tiles = 0;
    let mut copied = 0u64;
    for b in plan.bindings {
        let i = b.bounds_id;
        builder.push(TapeStep {
            run: b.run,
            operands: b.operands,
            scratch: b.scratch_span,
            kernel: b.kernel,
            wait: i,
            signal: i + 1,
            bounds_id: i,
            receipt_id: i,
        })?;
        ids.push(b.kernel);
        stages.push(b.backend.stage());
        tiles += u64::from(b.tiles);
        copied = copied.checked_add(b.copied_bytes).ok_or(Error::Budget)?;
        rows += u64::from(b.rows);
    }
    Ok(Program {
        tape: builder.build()?,
        ids,
        stages,
        rows,
        tiles,
        copied,
        mode: plan.mode,
        peak: plan.peak,
        key: plan.key,
    })
}
const LIMIT_STEPS: usize = crate::graph::LIMIT;
