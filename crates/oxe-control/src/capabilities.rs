use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct ControlCapabilities {
    pub protocol: u8,
    #[serde(default)]
    pub advertise_config: bool,
    #[serde(default)]
    pub direct: bool,
    #[serde(default)]
    pub can_reload: bool,
    #[serde(default)]
    pub can_edit_catalog: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_path: Option<std::path::PathBuf>,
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
            advertise_config: true,
            direct: false,
            can_reload: true,
            can_edit_catalog: true,
            config_path: None,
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
