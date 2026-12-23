//! Reduced-width strict MiniCPM5 fixture with tied deterministic weights.
use crate::{fixture, graph::*, plan::PhysicalPlan, Error};
use oxe_core::plan::PlanKey;
pub const LAYERS: usize = 40;
pub const DECODE: u32 = 1;
pub const PREFILL: u32 = 16;
pub(crate) const BLOCK: [MacroOp; 5] = [
    MacroOp::RmsNormLinear,
    MacroOp::QkvNormRope,
    MacroOp::GatedAttn {
        causal: true,
        gqa: 2,
        head_dim: 4,
        kv_fmt: Dtype::F32,
    },
    MacroOp::HyperConnChain,
    MacroOp::MoEBlock {
        routed: 16,
        shared: 1,
        act: Activation::SwiGlu,
    },
];
pub fn graph(rows: u32) -> Result<SemanticGraph, Error> {
    if !matches!(rows, DECODE | PREFILL) {
        return Err(Error::Coverage);
    }
    Ok(SemanticGraph::chain(
        fixture::tensor(rows),
        BLOCK.into_iter().cycle().take(LAYERS * BLOCK.len()),
    ))
}
pub fn plan(rows: u32, key: PlanKey, budget: u64) -> Result<PhysicalPlan, Error> {
    fixture::bind(&graph(rows)?, &BLOCK, key, budget)
}
