//! Image engine, milestone M0: one FLUX.2 klein single-stream block at real shapes.
//!
//! - [`types`]: shapes and the block's inputs/weights as plain f32 (shared by both paths).
//! - [`weights`]: GGUF tensor mapping for klein (dims from tensor shapes, Q8_0 access, dequantisation).
//! - [`dump`]: reader for the `SDPROBE` tensor dumps written by the patched sd.cpp (run ticket 013).
//! - [`reference`]: straightforward f32 implementation of the block, the yardstick for every error number.
//! - [`arith`]: activation rounding for the sd.cpp arithmetic-parity reference (W5-G).
//! - [`attn_float`]: f32 / f16 attention option of the fast path (F-IMG-ATTN; linears stay int8).
//! - [`fast`]: the int8 SMMLA path on a static per-thread plan (`int8-gemm` + `sched`).
//! - [`npu`]: the accelerator path of the fast model (oxn GEMMs for a budgeted subset of the linears).
//! - [`backend`]: the block-level backend trait the CPU path implements and an NPU path can implement later.
//!
//! Design: `IMAGE-ENGINE-DESIGN.md` at the repository root.

pub mod arith;
pub mod attn_float;
pub mod backend;
pub mod declarative;
pub mod dump;
pub mod fast;
pub mod fast_model;
pub mod model;
pub mod npu;
pub mod reference;
pub mod types;
pub mod weights;

pub mod ideogram46;
#[cfg(any(test, feature = "test-fixtures"))]
mod prod_fixture;
#[cfg(any(test, feature = "test-fixtures"))]
mod prod_model_fixture;

#[cfg(feature = "test-fixtures")]
pub fn klein_fixture() -> (fast_model::MemSource, model::ModelInput) {
    let mut rng = prod_fixture::Rng(0x1234_5678_9abc_def1);
    (
        prod_model_fixture::klein_source(1, 1, 7680, &mut rng),
        prod_model_fixture::klein_input(512, 4096, 7680, &mut rng),
    )
}

#[cfg(feature = "test-fixtures")]
pub fn klein_full_fixture() -> (fast_model::MemSource, model::ModelInput) {
    let mut rng = prod_fixture::Rng(0x1234_5678_9abc_def1);
    (
        prod_model_fixture::klein_source(5, 20, 7680, &mut rng),
        prod_model_fixture::klein_input(512, 4096, 7680, &mut rng),
    )
}
