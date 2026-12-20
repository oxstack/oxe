use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct HardwareSnapshot {
    pub silicon: String,
    pub os: String,
    pub total_bytes: Option<u64>,
    pub used_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub available_accelerators: Vec<String>,
    #[serde(flatten)]
    pub engine: EngineTelemetry,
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

/// Effective launch switches, including environment overrides.
#[derive(Debug, Serialize, Deserialize)]
pub struct LatinVocabOnly {
    pub qwen4: bool,
    pub nemo: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ControlStatus {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latin_vocab_only: Option<LatinVocabOnly>,
    pub hardware: HardwareSnapshot,
    pub state: ModelState,
    pub model: Option<String>,
    pub warm_kv_tokens: Option<u64>,
    pub active_requests: usize,
    pub queued_requests: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct HexagonV73 {
    pub hmx_w4a8: bool,
    pub dsa: bool,
    pub vtcm_draft: bool,
}

/// Optional fields attested by a single supervised engine process.
#[derive(Debug, Default, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct EngineTelemetry {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hexagon_v73: Option<HexagonV73>,
    pub active_backend: Option<String>,
    pub expert_slots_per_layer: Option<u64>,
    pub experts_per_layer: Option<u64>,
    pub process_swap_bytes: Option<u64>,
}
