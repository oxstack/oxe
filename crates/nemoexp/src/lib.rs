#[cfg(target_os = "linux")]
mod affinity;
mod cache;
pub mod descriptor;
mod dispatch;
pub mod eagle3;
mod engine;
pub mod fitq_nemo;
pub mod fp8_e4m3;
pub mod gdp_ref;
mod graph;
#[cfg(feature = "npu-prefill")]
mod hmx;
pub mod hypic;
#[cfg(target_os = "macos")]
mod metal;
mod route_prefetch;
mod slru_pool;
mod spectral_w1;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use metal::{oxf3_mxfp4, oxf3_mxfp4_batch};
pub mod mtp_screen;
pub mod mxfp4;
mod oracle;
mod oxmx4z;
mod pack_cache;
mod q4;
mod q4_sparse;
mod q5;
mod q5_planes;
mod q8;
mod rotation;
mod stats;
pub mod stq;
#[cfg(test)]
mod tekken_tests;
#[cfg(test)]
mod test_alloc;
pub mod tq4;
pub mod vq;
mod weights;
#[cfg(feature = "testkit")]
pub use engine::mini::{
    mini_batch_engine, mini_copy_engine, mini_engine, mini_stitch_engine, mini_stq_engine,
    mini_vq_engine,
};
pub use engine::{
    prefill_batch, Engine, NemoSession, NemoShared, PrefixStore, ReloadableNemo, Snapshot,
    MAX_VERIFY_ROWS,
};
pub use weights::{
    inspect, inspect_with_env, is_directory, kv_budget, kv_budget_mode, kv_fp8, kv_mode, kv_tq4,
    write_thin_bundle, KvMode, KV_BYTES, RESERVE,
};

/// Check a Linux CPU list with the same bounds and range rules as Nano affinity.
#[cfg(target_os = "linux")]
pub fn validate_cpu_list(value: &str) -> Result<()> {
    affinity::Mask::parse(value).map(|_| ())
}

type Result<T> = std::result::Result<T, String>;
type Row = Vec<f32>;
type Batch = Vec<Row>;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape {
    d: usize,
    vocab: usize,
    heads: usize,
    dk: usize,
    dv: usize,
    q: usize,
    att: usize,
    idx: usize,
    ih: usize,
    top: usize,
    latent: usize,
    hidden: usize,
    dense: usize,
    experts: usize,
}
const NANO: Shape = Shape {
    d: 3072,
    vocab: 262144,
    heads: 24,
    dk: 128,
    dv: 64,
    q: 16,
    att: 256,
    idx: 128,
    ih: 4,
    top: 2048,
    latent: 768,
    hidden: 4096,
    dense: 12288,
    experts: 512,
};
pub use engine::mesh_fleet;
pub mod vdraft_train;
pub mod vocab_mask;
pub use engine::xray;
