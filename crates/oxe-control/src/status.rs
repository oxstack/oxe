use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct HardwareSnapshot {
    pub silicon: String,
    pub os: String,
    pub total_bytes: Option<u64>,
    pub used_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub available_accelerators: Vec<String>,
    pub active_backend: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum ModelState {
    Ready,
    Loading,
    Busy,
    Hibernated,
    Empty,
    Offline,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ControlStatus {
    pub hardware: HardwareSnapshot,
    pub state: ModelState,
    pub model: Option<String>,
    pub warm_kv_tokens: Option<u64>,
    pub active_requests: usize,
    pub queued_requests: usize,
}
