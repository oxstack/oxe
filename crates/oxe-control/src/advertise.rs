#![forbid(unsafe_code)]
//! Typed catalogue edits. Launch arguments, paths and credentials never cross this interface.
use crate::admission::Fit;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub use crate::opt_ins::{CpuPlacement, KvMode, PrefillMode};

impl PrefillMode {
    pub fn w4a8(self) -> bool {
        matches!(self, Self::W4a8Hmx | Self::W4a8W8a8Hmx)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VariantProfile {
    pub enabled: Option<bool>,
    pub alias: Option<String>,
    pub context_window: Option<u32>,
    pub prefill: Option<PrefillMode>,
    pub placement: Option<CpuPlacement>,
    pub kv_mode: Option<KvMode>,
}

pub fn valid_alias(id: &str) -> bool {
    (1..=128).contains(&id.len())
        && !id.starts_with('-')
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._:-".contains(&b))
}

/// An implicit Exact route is reserved even when the public Exact ID is renamed.
pub fn validate_strict_alias(
    alias: &str,
    base: &str,
    mode: &str,
    reserved: &BTreeMap<String, &str>,
) -> Result<(), String> {
    if let Some(owner) = reserved.get(alias) {
        if *owner != base || mode != "strict" {
            return Err(format!(
                "Model {base:?} {mode} route {alias:?} is reserved for Exact on model {owner:?}. Choose a different ID or alias."
            ));
        }
    }
    Ok(())
}

impl VariantProfile {
    pub fn validate(&self, strict: bool, max_output: u32) -> Result<(), String> {
        if self.alias.as_deref().is_some_and(|a| !valid_alias(a)) {
            return Err("invalid variant alias".into());
        }
        if self.context_window.is_some_and(|n| n < max_output.max(1)) {
            return Err("context must cover max_output".into());
        }
        if strict && self.prefill.is_some_and(PrefillMode::w4a8) {
            return Err("Exact requires full precision when reading prompts".into());
        }
        Ok(())
    }

    /// Only an unset turbo profile inherits the additional W8A8 capability.
    pub fn resolve_turbo(
        &self,
        context: u32,
        automatic_w4a8: bool,
        caps: &HostCapabilities,
    ) -> LaunchProfile {
        let mut launch = self.resolve(context, automatic_w4a8);
        if self.prefill.is_none() && automatic_w4a8 && caps.w8a8_supported {
            launch.prefill = PrefillMode::W4a8W8a8Hmx;
        }
        launch
    }

    pub fn resolve(&self, context: u32, automatic_w4a8: bool) -> LaunchProfile {
        LaunchProfile {
            context_window: self.context_window.unwrap_or(context),
            prefill: self.prefill.unwrap_or(if automatic_w4a8 {
                PrefillMode::W4a8Hmx
            } else {
                PrefillMode::Auto
            }),
            placement: self.placement.unwrap_or_default(),
            kv_mode: self.kv_mode.unwrap_or_default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchProfile {
    pub context_window: u32,
    pub prefill: PrefillMode,
    pub placement: CpuPlacement,
    pub kv_mode: KvMode,
}

pub fn remove_flags(args: &mut Vec<String>, flags: &[&str]) {
    let mut skip = false;
    args.retain(|arg| {
        if std::mem::take(&mut skip) {
            return false;
        }
        if flags.contains(&arg.split('=').next().unwrap_or_default()) {
            skip = !arg.contains('=') && arg != "--no-fast-alias";
            return false;
        }
        true
    });
}

pub fn npu_active(args: &[String]) -> bool {
    args.windows(2)
        .rfind(|a| a[0] == "--oxe-npu-prefill")
        .is_some_and(|a| !matches!(a[1].as_str(), "off" | "none"))
}

impl LaunchProfile {
    /// Compile before binding the context and the public aliases. Explicit masks win.
    pub fn configure(self, args: &mut Vec<String>) {
        use PrefillMode::*;
        remove_flags(args, &["--oxe-w4a8-moe", "--oxe-w8a8"]);
        if self.prefill != Auto {
            remove_flags(args, &["--oxe-npu-attn"]);
            if self.prefill == CpuOnly {
                remove_flags(args, &["--oxe-npu-prefill", "--oxe-gpu-prefill"]);
            } else {
                if !npu_active(args) {
                    remove_flags(args, &["--oxe-npu-prefill"]);
                    args.extend(["--oxe-npu-prefill".into(), "auto".into()]);
                }
                args.extend([
                    "--oxe-npu-attn".into(),
                    if self.prefill == StrictHybrid {
                        "hybrid"
                    } else {
                        "auto"
                    }
                    .into(),
                ]);
            }
        }
        if npu_active(args) {
            // Also pin Off so ambient quantization cannot taint a strict launch.
            args.extend([
                "--oxe-w4a8-moe".into(),
                if self.prefill.w4a8() { "auto" } else { "off" }.into(),
                "--oxe-w8a8".into(),
                if self.prefill == W4a8W8a8Hmx {
                    "auto"
                } else {
                    "off"
                }
                .into(),
            ]);
        }
        if self.placement != CpuPlacement::Auto {
            remove_flags(args, &["--oxe-placement"]);
            args.extend([
                "--oxe-placement".into(),
                if self.placement == CpuPlacement::Quiet {
                    "quiet"
                } else {
                    "all"
                }
                .into(),
            ]);
        }
        if matches!(self.kv_mode, KvMode::Q4 | KvMode::Q8) {
            remove_flags(
                args,
                &[
                    "--oxe-kv-quant",
                    "--cache-type-k",
                    "--cache-type-v",
                    "-ctk",
                    "-ctv",
                ],
            );
            args.extend([
                "--oxe-kv-quant".into(),
                if self.kv_mode == KvMode::Q4 {
                    "q4_0"
                } else {
                    "q8_0"
                }
                .into(),
            ]);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AdvertiseSettings {
    pub advertised: bool,
    pub strict: VariantProfile,
    pub fast: VariantProfile,
    pub turbo: VariantProfile,
}
impl Default for AdvertiseSettings {
    fn default() -> Self {
        Self {
            advertised: true,
            strict: Default::default(),
            fast: Default::default(),
            turbo: Default::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApplyMode {
    #[default]
    ReloadWhenIdleOrNow,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdvertisePatch {
    pub revision: String,
    #[serde(default)]
    pub apply_mode: ApplyMode,
    pub models: Vec<ModelPatch>,
    #[serde(default)]
    pub recommended_client_model: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ModelPatch {
    pub id: String,
    pub advertised: Option<bool>,
    pub strict: Option<VariantProfile>,
    pub fast: Option<VariantProfile>,
    pub turbo: Option<VariantProfile>,
    pub long_ctx_1m: Option<bool>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HostCapabilities {
    pub npu_available: bool,
    #[serde(default)]
    pub npu_fitq_supported: bool,
    pub w4a8_moe_supported: bool,
    pub w8a8_supported: bool,
    #[serde(default)]
    pub adreno_vulkan: Option<String>,
    pub kv_quant_supported: bool,
    pub nvme_kv_supported: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdvertiseConfigResponse {
    #[serde(default)]
    pub needs_reload: bool,
    pub revision: String,
    pub host_capabilities: HostCapabilities,
    pub models: Vec<AdvertisedModel>,
    pub recommended_client_model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitqDetails {
    pub format: String,
    pub active_bytes: u64,
    pub disk_bytes: u64,
    pub residency_mode: String,
    pub default_precision: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdvertisedModel {
    #[serde(flatten, default, skip_serializing_if = "Option::is_none")]
    pub fitq: Option<FitqDetails>,
    pub id: String,
    pub kind: String,
    pub advertised: bool,
    pub is_moe: bool,
    #[serde(default)]
    pub other_routes: Vec<String>,
    pub base_context_window: u32,
    pub context_presets: Vec<u32>,
    pub prefill_choices: Vec<PrefillMode>,
    pub placement_choices: Vec<CpuPlacement>,
    pub kv_choices: Vec<KvMode>,
    pub variants: BTreeMap<String, VariantState>,
    pub long_ctx_1m: LongContext,
}

impl AdvertisedModel {
    pub fn supports_long_memory(&self) -> bool {
        self.fitq.is_none() && self.long_ctx_1m.supported
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LongContext {
    pub supported: bool,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VariantState {
    pub enabled: bool,
    pub alias: String,
    pub profile: VariantProfile,
    pub effective_prefill: PrefillMode,
    pub effective_placement: CpuPlacement,
    pub effective_kv_mode: KvMode,
    pub context_window: u32,
    pub reload_on_switch: bool,
    pub prefill_dma_estimate_bytes: Option<u64>,
    pub required_available_bytes: Option<u64>,
    pub fit: Option<Fit>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdvertiseApplyResponse {
    pub saved: bool,
    pub reloaded: bool,
    pub restarted_active: bool,
    pub needs_reload: bool,
    pub reason: Option<String>,
    pub models: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn older_capabilities_do_not_enable_the_editor() {
        use crate::capabilities::ControlCapabilities;
        let mut legacy = json!(HostCapabilities::default());
        legacy.as_object_mut().unwrap().remove("npu_fitq_supported");
        assert!(
            !serde_json::from_value::<HostCapabilities>(legacy)
                .unwrap()
                .npu_fitq_supported
        );
        let mut caps = json!(ControlCapabilities::default());
        assert_eq!(caps["advertise_config"], true);
        caps.as_object_mut().unwrap().remove("advertise_config");
        assert!(
            !serde_json::from_value::<ControlCapabilities>(caps)
                .unwrap()
                .advertise_config
        );
    }

    #[test]
    fn turbo_inherits_w8a8_only_on_eligible_launches() {
        use PrefillMode::*;
        let mut profile = VariantProfile::default();
        let caps = HostCapabilities {
            w8a8_supported: true,
            ..Default::default()
        };
        assert_eq!(profile.resolve(4096, false).prefill, Auto);
        assert_eq!(profile.resolve(4096, true).prefill, W4a8Hmx);
        assert_eq!(profile.resolve_turbo(4096, false, &caps).prefill, Auto);
        assert_eq!(
            profile
                .resolve_turbo(4096, true, &Default::default())
                .prefill,
            W4a8Hmx
        );
        assert_eq!(
            profile.resolve_turbo(4096, true, &caps).prefill,
            W4a8W8a8Hmx
        );
        for mode in [Auto, CpuOnly, W4a8Hmx] {
            profile.prefill = Some(mode);
            assert_eq!(profile.resolve_turbo(4096, true, &caps).prefill, mode);
        }
    }

    #[test]
    fn defaults_and_closed_patch_schema() {
        let settings: AdvertiseSettings = serde_json::from_str("{}").unwrap();
        assert!(settings.advertised);
        assert_eq!(
            settings.strict.resolve(8192, false).prefill,
            PrefillMode::Auto
        );
        let body = json!({"revision":"x","models":[{"id":"m","fast":{"prefill":"w4a8_w8a8_hmx","placement":"all_cores"}}]});
        let patch: AdvertisePatch = serde_json::from_value(body.clone()).unwrap();
        assert_eq!(
            serde_json::from_value::<AdvertisePatch>(json!(patch)).unwrap(),
            patch
        );
        let fast = patch.models[0].fast.as_ref().unwrap();
        assert!(fast.validate(true, 1).is_err());
        assert!(fast.validate(false, 1).is_ok());
        for key in ["arguments", "environment", "binary", "model"] {
            let mut bad = body.clone();
            bad["models"][0]["fast"][key] = json!("bad");
            assert!(serde_json::from_value::<AdvertisePatch>(bad).is_err());
        }
        for id in ["", "-flag", "path/to/model", "a\nb"] {
            assert!(!valid_alias(id));
        }
    }
}
