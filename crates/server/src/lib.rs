//! oxe-server: an OpenAI-compatible HTTP server shaped like llama-server, over the
//! [`engine::Engine`] trait (real engine: crates/model once M2 lands; [`engine::StubEngine`]
//! until then). See archived docs/lab-notes/SERVER.md.

mod adaptive_drafter;
pub mod anthropic;
pub mod api;
pub mod batch;
pub mod bg_pack;
pub mod cache;
mod compiler_oracle;
mod cow_pool;
pub mod cpu_pools;
pub mod decision;
pub mod defaults;
pub mod echo;
pub mod engine;
mod ev_depth;
pub mod fair;
#[cfg(all(
    feature = "flash",
    any(target_os = "linux", target_os = "macos"),
    any(target_arch = "aarch64", feature = "fitq-testkit")
))]
pub mod fitq_engine;
pub mod fitq_sidecar;
#[cfg(feature = "flash")]
pub mod flash_engine;
pub mod flash_switches;
pub mod generate;
mod hot_session;
pub mod http;
mod hypic;
mod memo;
mod memory_governor;
pub mod mesh_dispatch;
mod metrics;
pub mod mlx;
pub mod mtp_guard;
pub mod nemo;
pub mod oxe_engine;
pub mod prefix_store;
#[cfg(all(test, not(feature = "flash")))]
mod qwen4_batch;
#[cfg(feature = "flash")]
pub mod qwen4_engine;
pub mod responses;
pub mod routing;
pub mod sampling;
pub mod series;
pub mod service;
mod shadow_strict;
mod spec_cost;
mod telemetry;
pub mod tune;
// Exercise the pure Rust planner even when native graph kernels are unavailable.
#[cfg(all(test, not(feature = "flash")))]
#[allow(dead_code)]
mod spec_tree;
pub mod startup_check;
pub mod state_store;
pub mod upgrade;
pub mod workspace_sam;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_echo;
#[cfg(test)]
mod tests_flash_prefix;
#[cfg(test)]
mod tests_flash_prod;
#[cfg(test)]
mod tests_hotfix;
#[cfg(test)]
mod tests_lan_share;
#[cfg(test)]
mod tests_leftovers;
#[cfg(test)]
mod tests_long_append;
#[cfg(test)]
mod tests_mtp_sampled;
#[cfg(test)]
mod tests_oxe_state;
#[cfg(test)]
mod tests_state;
#[cfg(test)]
mod tests_state_clear;
#[cfg(test)]
mod tests_state_p2b;
#[cfg(test)]
mod tests_state_v013;
#[cfg(test)]
mod tests_store_depth;
#[cfg(test)]
mod tests_v013_int;
#[cfg(test)]
mod tests_v014_session;
#[cfg(test)]
mod tests_v020_fair;
#[cfg(test)]
mod tests_v020_hints;
#[cfg(test)]
mod tests_v020_legacy;
#[cfg(test)]
mod tests_v020_openai;
#[cfg(test)]
mod tests_v020_rewrite;
#[cfg(test)]
mod tests_v020_round1;
#[cfg(test)]
mod tests_v020_timings;

#[cfg(test)]
mod tests_thinking_budget;

mod forced_tool;
pub mod json_ff;
mod thinking_budget;
mod tool_sam;

pub mod images;
pub mod realtime;
#[cfg(test)]
mod tests_http_batch;
