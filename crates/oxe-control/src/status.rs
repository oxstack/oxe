use serde::{Deserialize, Serialize};

/// Last desktop reclaim observed by this supervisor, independent of child lifetime.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesktopReclaim {
    pub freed_mib: u64,
    pub before_mib: u64,
    pub after_mib: u64,
    pub elapsed_ms: u64,
    pub oxe_swap_bytes: u64,
}

impl std::fmt::Display for DesktopReclaim {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Desktop reclaim  +{} MiB · {} → {} MiB in {} ms · oxe swap={} B",
            self.freed_mib, self.before_mib, self.after_mib, self.elapsed_ms, self.oxe_swap_bytes
        )
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct HardwareSnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub desktop_reclaim: Option<DesktopReclaim>,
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
    pub parked_workers: Vec<ParkedWorker>,
    #[serde(default)]
    pub has_unloadable_workers: bool,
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

#[derive(Debug, Serialize, Deserialize)]
pub struct ParkedWorker {
    pub model: String,
    pub kind: String,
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
    pub runtime: Option<RuntimeTelemetry>,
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
        self.runtime == other.runtime
            && self.silicon == other.silicon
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

#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertResidency {
    /// Minimum number of READY expert slots across the routed layers.
    pub resident: usize,
    pub total: usize,
    pub all_warm: usize,
    pub layers: usize,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeCoverage {
    pub w4a8_layers: usize,
    pub native_cpu_layers: usize,
}

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchWidth {
    pub active: usize,
    pub peak: usize,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Latency {
    pub last_ms: u64,
    pub ema_ms: u64,
}

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, Deserialize)]
pub struct Acceptance {
    pub accepted: u64,
    pub proposed: u64,
}

impl Acceptance {
    pub fn rate(self) -> Option<f64> {
        (self.proposed > 0).then(|| self.accepted as f64 / self.proposed as f64)
    }
}

// Derive the ratio from the same pair of counters on both sides of the wire.
impl Serialize for Acceptance {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let rate = self.rate();
        let mut stage =
            serializer.serialize_struct("Acceptance", 2 + usize::from(rate.is_some()))?;
        stage.serialize_field("accepted", &self.accepted)?;
        stage.serialize_field("proposed", &self.proposed)?;
        if let Some(rate) = rate {
            stage.serialize_field("rate", &rate)?;
        }
        stage.end()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cascade {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sam: Option<Acceptance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_sam: Option<Acceptance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dflash2: Option<Acceptance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp: Option<Acceptance>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeTelemetry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experts: Option<ExpertResidency>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe: Option<MoeCoverage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cascade: Option<Cascade>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<BatchWidth>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft: Option<Latency>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_tool_call: Option<Latency>,
}

impl RuntimeTelemetry {
    /// Keep units and missing measurements consistent across the local clients.
    pub fn lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if let Some(e) = self.experts {
            lines.push(format!(
                "Experts  {}/{} resident per layer · {}/{} layers all_warm",
                e.resident, e.total, e.all_warm, e.layers
            ));
        }
        if let Some(m) = self.moe {
            lines.push(format!(
                "MoE layers  {} W4A8 · {} native/CPU",
                m.w4a8_layers, m.native_cpu_layers
            ));
        }
        if let Some(b) = self.batch {
            lines.push(format!("Batch  B={} · peak {}", b.active, b.peak));
        }
        if let Some(c) = &self.cascade {
            for (name, stage) in [
                ("SAM", c.sam),
                ("ToolSam", c.tool_sam),
                ("DFlash2", c.dflash2),
                ("MTP", c.mtp),
            ] {
                if let Some(s) = stage {
                    if let Some(rate) = s.rate() {
                        lines.push(format!(
                            "{name}  {}/{} accepted ({:.1}%)",
                            s.accepted,
                            s.proposed,
                            100. * rate
                        ));
                    }
                }
            }
        }
        for (name, sample) in [
            ("TTFT", self.ttft),
            ("First tool call", self.first_tool_call),
        ] {
            if let Some(l) = sample {
                lines.push(format!("{name}  {} ms · EMA {} ms", l.last_ms, l.ema_ms));
            }
        }
        lines
    }
}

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
    fn acceptance_only_includes_a_rate_for_measured_proposals() {
        assert_eq!(
            serde_json::to_value(Acceptance::default()).unwrap(),
            serde_json::json!({"accepted":0,"proposed":0})
        );
        assert_eq!(
            serde_json::to_value(Acceptance {
                accepted: 0,
                proposed: 4
            })
            .unwrap(),
            serde_json::json!({"accepted":0,"proposed":4,"rate":0.0})
        );
    }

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
