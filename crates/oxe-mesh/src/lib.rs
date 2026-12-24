#![forbid(unsafe_code)]
pub mod adaptive;
pub mod attune_kv;
pub mod codec;
pub mod coordinator;
pub mod fleet;
pub mod nemo;
pub mod partition;
pub mod peer;
pub mod planner;
pub mod real;
pub mod stage;
pub mod wire;
pub mod wire_group;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
