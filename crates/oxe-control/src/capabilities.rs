use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct ControlCapabilities {
    pub protocol: u8,
    pub chat: bool,
    pub responses: bool,
    pub anthropic: bool,
    pub speech: bool,
    pub transcription: bool,
    pub image_generation: bool,
    pub cluster_routing: bool,
    pub streaming_kv_prefill: bool,
    pub single_file_qwen4_mtp: bool,
}

impl Default for ControlCapabilities {
    fn default() -> Self {
        Self {
            protocol: 1,
            chat: true,
            responses: true,
            anthropic: true,
            speech: true,
            transcription: false,
            image_generation: true,
            cluster_routing: false,
            streaming_kv_prefill: false,
            single_file_qwen4_mtp: true,
        }
    }
}
