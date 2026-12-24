use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct HardwareSnapshot {
    pub silicon: String,
    pub os: String,
    pub total_bytes: Option<u64>,
    pub used_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub available_accelerators: Vec<String>,
    #[serde(default)]
    pub adreno_vulkan: Option<String>,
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
    #[serde(default)]
    pub mesh_peers: Vec<serde_json::Value>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitq_hmx: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w8a8: Option<bool>,
    pub dsa: bool,
    pub vtcm_draft: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThroughputPhase {
    #[default]
    Idle,
    Prefill,
    Decode,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LastThroughput {
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub generated_tokens: u64,
    #[serde(default, with = "rate")]
    pub prefill_tok_s: Option<f64>,
    #[serde(default, with = "rate")]
    pub decode_tok_s: Option<f64>,
}

impl PartialEq for LastThroughput {
    fn eq(&self, other: &Self) -> bool {
        self.prompt_tokens == other.prompt_tokens
            && self.cached_tokens == other.cached_tokens
            && self.generated_tokens == other.generated_tokens
            && rate::tenths(self.prefill_tok_s) == rate::tenths(other.prefill_tok_s)
            && rate::tenths(self.decode_tok_s) == rate::tenths(other.decode_tok_s)
    }
}

impl Eq for LastThroughput {}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ThroughputTelemetry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub silicon: Option<serde_json::Value>,
    pub phase: ThroughputPhase,
    pub active_requests: usize,
    pub prompt_tokens: u64,
    pub prompt_total: u64,
    pub cached_tokens: u64,
    pub generated_tokens: u64,
    #[serde(default, with = "rate")]
    pub prefill_tok_s: Option<f64>,
    #[serde(default, with = "rate")]
    pub decode_tok_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last: Option<LastThroughput>,
}

impl PartialEq for ThroughputTelemetry {
    fn eq(&self, other: &Self) -> bool {
        self.silicon == other.silicon
            && self.phase == other.phase
            && self.active_requests == other.active_requests
            && self.prompt_tokens == other.prompt_tokens
            && self.prompt_total == other.prompt_total
            && self.cached_tokens == other.cached_tokens
            && self.generated_tokens == other.generated_tokens
            && rate::tenths(self.prefill_tok_s) == rate::tenths(other.prefill_tok_s)
            && rate::tenths(self.decode_tok_s) == rate::tenths(other.decode_tok_s)
            && self.last == other.last
    }
}

impl Eq for ThroughputTelemetry {}

mod rate {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(super) fn tenths(value: Option<f64>) -> Option<u64> {
        let scaled = (value? * 10.0).round();
        (0.0..u64::MAX as f64)
            .contains(&scaled)
            .then_some(scaled as u64)
    }

    fn rounded(value: Option<f64>) -> Option<f64> {
        tenths(value).map(|n| n as f64 / 10.0)
    }

    pub fn serialize<S: Serializer>(value: &Option<f64>, s: S) -> Result<S::Ok, S::Error> {
        rounded(*value).serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
        Option::<f64>::deserialize(d).map(rounded)
    }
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub throughput: Option<ThroughputTelemetry>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_engine_telemetry_and_rounded_throughput() {
        let legacy: EngineTelemetry =
            serde_json::from_str(r#"{"active_backend":"CPU","process_swap_bytes":0}"#).unwrap();
        assert!(legacy.throughput.is_none());
        assert!(serde_json::to_value(legacy)
            .unwrap()
            .get("throughput")
            .is_none());

        let telemetry = ThroughputTelemetry {
            phase: ThroughputPhase::Decode,
            prefill_tok_s: Some(391.398),
            decode_tok_s: Some(42.333),
            ..Default::default()
        };
        let json = serde_json::to_value(&telemetry).unwrap();
        assert_eq!(json["phase"], "decode");
        assert_eq!(json["prefill_tok_s"], 391.4);
        assert_eq!(json["decode_tok_s"], 42.3);
        assert!(json.get("last").is_none());
        assert_eq!(
            serde_json::from_value::<ThroughputTelemetry>(json).unwrap(),
            telemetry
        );
    }
}
