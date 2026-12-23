//! Reduced-width strict qualification plans. The sparse families exercise
//! a recurrent and a sparse layer with deterministic eight-channel weights.
//! Production kernel registration remains explicit in plan::bind.
use crate::{
    adapters::{klein, minicpm5},
    fixture,
    graph::*,
    lower::Program,
    plan::PhysicalPlan,
    Error,
};
use oxe_core::plan::PlanKey;

#[derive(Clone, Copy, Debug)]
pub enum Family {
    MiniCpm5,
    Flux2Klein,
    Qwen4Fitq2,
    Nano95B,
}

pub(crate) const GDN: MacroOp = MacroOp::RecurrentScan {
    kind: Scan::Gdn,
    chunk_wy: 4,
};
pub(crate) const GDP: MacroOp = MacroOp::RecurrentScan {
    kind: Scan::Gdp,
    chunk_wy: 4,
};
pub(crate) const QSA: MacroOp = MacroOp::SparseAttn {
    kind: Sparse::Qsa,
    topk: 2,
};
pub(crate) const DSA: MacroOp = MacroOp::SparseAttn {
    kind: Sparse::Dsa,
    topk: 2,
};
pub(crate) const QMOE: MacroOp = MacroOp::MoEBlock {
    routed: 8,
    shared: 1,
    act: Activation::SwiGlu,
};
pub(crate) const NMOE: MacroOp = MacroOp::MoEBlock {
    routed: 10,
    shared: 1,
    act: Activation::SqRelu,
};

impl Family {
    pub fn graph(self, rows: u32) -> Result<SemanticGraph, Error> {
        if !matches!(rows, 1 | 16) {
            return Err(Error::Coverage);
        }
        let (scan, sparse, moe) = match self {
            Self::MiniCpm5 => return minicpm5::graph(rows),
            Self::Flux2Klein if rows == klein::ROWS => return Ok(klein::graph()),
            Self::Flux2Klein => return Err(Error::Coverage),
            Self::Qwen4Fitq2 => (GDN, QSA, QMOE),
            Self::Nano95B => (GDP, DSA, NMOE),
        };
        Ok(SemanticGraph::chain(
            fixture::tensor(rows),
            [
                MacroOp::RmsNormLinear,
                scan,
                moe,
                MacroOp::RmsNormLinear,
                MacroOp::QkvNormRope,
                sparse,
                moe,
            ]
            .into_iter()
            .cycle()
            .take(28),
        ))
    }
    pub fn plan(self, rows: u32, key: PlanKey, budget: u64) -> Result<PhysicalPlan, Error> {
        let graph = self.graph(rows)?;
        let mut ops = Vec::new();
        for r in &graph.regions {
            if !ops.contains(&r.op) {
                ops.push(r.op)
            }
        }
        fixture::bind(&graph, &ops, key, budget)
    }
    pub fn compile(self, rows: u32, key: PlanKey, budget: u64) -> Result<Program, Error> {
        crate::compile_to_tape(self.plan(rows, key, budget)?)
    }
}
