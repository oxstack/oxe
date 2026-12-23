//! Klein 4B conditioning, one denoising pass and tiled INT8 decode.
use crate::{fixture, graph::*, plan::PhysicalPlan, Error};
use oxe_core::plan::PlanKey;
pub const ROWS: u32 = 16;
pub(crate) const DOUBLE: MacroOp = MacroOp::DitBlock {
    double: true,
    adaln: true,
    ras_mask: false,
};
pub(crate) const SINGLE: MacroOp = MacroOp::DitBlock {
    double: false,
    adaln: true,
    ras_mask: false,
};
pub(crate) const DECODE: MacroOp = MacroOp::VaeConvTile { i8: true, halo: 1 };
pub fn graph() -> SemanticGraph {
    SemanticGraph::chain(
        fixture::tensor(ROWS),
        std::iter::once(MacroOp::RmsNormLinear)
            .chain(std::iter::repeat_n(DOUBLE, 5))
            .chain(std::iter::repeat_n(SINGLE, 20))
            .chain([DECODE]),
    )
}
pub fn plan(key: PlanKey, budget: u64) -> Result<PhysicalPlan, Error> {
    fixture::bind(
        &graph(),
        &[MacroOp::RmsNormLinear, DOUBLE, SINGLE, DECODE],
        key,
        budget,
    )
}
