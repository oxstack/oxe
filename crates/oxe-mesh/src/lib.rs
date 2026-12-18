#![forbid(unsafe_code)]
pub mod adaptive;
pub mod codec;
pub mod coordinator;
pub mod nemo;
pub mod planner;
pub mod real;
pub mod stage;
pub mod wire;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
