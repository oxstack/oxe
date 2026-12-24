//! qwen35moe (and dense qwen35) model side of the engine: descriptor, file-backed repacked
//! weights, static plan, and the decode engine with llama.cpp-exact math.

pub mod admission;
#[cfg(target_os = "linux")]
mod ane;
pub mod check;
pub mod cohort_kv;
pub mod desc;
pub mod dflash;
#[cfg(feature = "npu-prefill")]
pub mod dflash_npu;
pub mod diet;
pub mod engine;
pub mod episodic;
#[cfg(feature = "f32-reference")]
pub mod f32_reference;
pub mod fitq_minicpm5;
/// Long-context fused-attention numeric reference (bench / tests only: `oxe fused-ref`).
#[cfg(any(test, feature = "f32-reference"))]
pub mod fused_ref;
mod hydra_policy;
#[cfg(feature = "hyperdrive")]
mod hyperdrive;
pub mod tune;
#[cfg(feature = "hyperdrive")]
pub use hyperdrive::QwenTarget;
pub mod load;
pub mod mlx;
pub mod mtp;
#[cfg(feature = "npu-prefill")]
pub mod npu_prefill;
pub mod npu_rows;
pub mod plan;
pub mod spec_tree;
#[cfg(any(test, feature = "testkit"))]
pub mod testkit;
pub mod triple;
pub mod vk_attn;
pub mod weights;

#[cfg(test)]
mod tests;

#[cfg(feature = "npu-prefill")]
pub(crate) mod cpu_recurrent;

/// Experimental private target with its own bounded KV and no strict-state export.
#[cfg(feature = "resident")]
pub fn resident_target(
    path: &std::path::Path,
    compact: bool,
) -> Result<oxe_gpu::resident::Resident, Box<dyn std::error::Error>> {
    let file = gguf::Gguf::open(path)?;
    let budget = weights::mem_available_bytes()
        .ok_or("memory budget unavailable")?
        .saturating_sub(1536 << 20);
    oxe_gpu::resident::Resident::open(&file, budget, compact)
}
pub use hydra::CopyRamp;
pub use kernels_sys::forge::{forge_fallbacks, forge_hits};
pub use oxe_silicon_abi::engine::{Layer as LayerTape, Team as LayerTeam};
