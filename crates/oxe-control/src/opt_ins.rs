//! Shared explanations. IDs are scoped to the option group and match wire values.
use crate::advertise::HostCapabilities;
use crate::settings::Settings;
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Clone, Copy, Debug)]
pub struct Descriptor {
    pub id: &'static str,
    pub title: &'static str,
    pub summary: &'static str,
    pub benefit: &'static str,
    pub downside: &'static str,
    pub warning: Option<&'static str>,
    pub tech_detail: &'static str,
}

impl fmt::Display for Descriptor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({})  {}\n  + {}\n  − {}",
            self.title, self.tech_detail, self.summary, self.benefit, self.downside
        )?;
        if let Some(w) = self.warning {
            write!(f, "\n  WARNING  {w}")?;
        }
        Ok(())
    }
}

macro_rules! option {
    (@warning) => { None };
    (@warning $w:literal) => { Some($w) };
    ($id:literal, $title:expr, $summary:literal, $plus:literal, $minus:literal, $detail:literal $(, $warning:literal)?) => {
        Descriptor {
            id: $id,
            title: $title,
            summary: $summary,
            benefit: $plus,
            downside: $minus,
            tech_detail: $detail,
            warning: option!(@warning $($warning)?),
        }
    };
}

pub const COMPACT_PROMPTS: &str = "Compact prompt acceleration";
pub const EIGHT_BIT_COMPUTE: &str = "8-bit compute";
pub const COMPACT_FOLDER: &str = "Compact model folder";

pub const IMAGE_MODES: &[Descriptor] = &[
    option!(
        "strict",
        "Exact",
        "Draws with the full set of steps at reference precision.",
        "Keeps more fine detail.",
        "Takes longer to finish.",
        ":strict"
    ),
    option!(
        "fast",
        "Fast",
        "Uses faster 8-bit math on supported hardware and 8 steps for 512×512 Ideogram generations.",
        "See results sooner.",
        "Small details may change.",
        ":fast"
    ),
    option!(
        "turbo",
        "Turbo",
        "Uses 6 steps for Ideogram and 3 for Klein by default.",
        "Try more ideas in less time.",
        "Textures and lettering may lose detail.",
        ":turbo"
    ),
];
pub const FORMAT_EXPLANATIONS: &[Descriptor] = &[
    option!(
        "gguf",
        "Local model file",
        "Bundles model weights in a portable file.",
        "Easy to move between computers.",
        "Some models need separate helper files.",
        "GGUF"
    ),
    option!(
        "fitq2",
        COMPACT_FOLDER,
        "Stores the model in smaller parts.",
        "Can load parts as needed.",
        "Keep the folder together.",
        "FITQ2"
    ),
    option!(
        "mlx",
        "Apple model folder",
        "Stores a model for Apple silicon.",
        "Works with compatible Mac tools.",
        "Keep all files together.",
        "MLX"
    ),
];
pub fn image_readiness_label(status: &str) -> &'static str {
    match status {
        "RunnableNow" => "Ready to add",
        "NeedsSetup" => "Needs additional files",
        "RecognizedPending" => "Support in progress",
        _ => "Check model files",
    }
}
pub const MODES: &[Descriptor] = &[
    option!(
        "strict",
        "Exact",
        "Uses exact math and all experts the model chooses, without speed shortcuts.",
        "Lossless and repeatable with the same settings.",
        "Full chat memory can use more RAM. Replies may take longer.",
        "base ID or :strict"
    ),
    option!(
        "fast",
        "Fast",
        "Uses hardware acceleration for prompt reading when available.",
        "Keeps code syntax and tool markers protected when checking guesses.",
        "Small wording and accuracy changes are possible.",
        ":fast"
    ),
    option!(
        "turbo",
        "Turbo",
        "Uses looser checks on guesses and can skip some work on long prompts.",
        "Aims for the shortest turnaround on supported models.",
        "Long prompts, tricky math, code and facts can be less accurate.",
        ":turbo"
    ),
    option!(
        "1m",
        "1M Context",
        "Uses exact math with space for 1M tokens by paging chat history to your SSD.",
        "Fits whole repositories and large documents with less chat history in RAM.",
        "Reloads the model, uses SSD space and recalls old turns more slowly.",
        ":1m"
    ),
];
pub fn mode(id: &str) -> Option<&'static Descriptor> {
    MODES.iter().find(|d| d.id == id)
}

#[derive(Clone, Copy, Debug)]
pub struct ModeTradeoff {
    pub when_to_use: &'static str,
    pub quality: &'static str,
    pub speed: &'static str,
}

pub fn mode_tradeoff(mode: &str) -> Option<ModeTradeoff> {
    let (when_to_use, quality, speed) = match mode {
        "strict" => (
            "Coding, math and verification",
            "Lossless",
            "Standard speed",
        ),
        "fast" => (
            "Everyday work with long prompts",
            "Near-identical to Exact",
            "Faster prompt reading where supported",
        ),
        "turbo" => (
            "Rapid iteration and summarization",
            "Accuracy can drop",
            "Aims for maximum speed",
        ),
        "1m" => (
            "Whole repositories and large documents",
            "Exact math with SSD-backed history",
            "Slower access to old turns",
        ),
        _ => return None,
    };
    Some(ModeTradeoff {
        when_to_use,
        quality,
        speed,
    })
}

pub fn switch_label(reloads: bool) -> &'static str {
    if reloads {
        "Reloads on switch"
    } else {
        "Instant switch"
    }
}

pub fn mode_guide() -> String {
    let mut out = String::from("Choosing a text mode\n");
    for d in MODES {
        if let Some(tradeoff) = mode_tradeoff(d.id) {
            out.push_str(&format!(
                "  {:<19} {:<12} {}\n",
                d.tech_detail, d.title, tradeoff.when_to_use
            ));
        }
    }
    out
}

/// Additional limits on top of each model's advertised choices.
pub fn supports_prefill(caps: &HostCapabilities, mode: &str, prefill: PrefillMode) -> bool {
    use PrefillMode::*;
    match prefill {
        Auto | CpuOnly => true,
        StrictHmx | StrictHybrid => caps.npu_available,
        W4a8Hmx | W4a8W8a8Hmx => {
            matches!(mode, "fast" | "turbo")
                && caps.npu_available
                && caps.w4a8_moe_supported
                && (prefill != W4a8W8a8Hmx || caps.w8a8_supported)
        }
    }
}

// Each entry defines its serialized spelling, typed choice and explanation.
// Keep the public imports in advertise.rs stable for existing clients.
macro_rules! choices {
    ($ty:ident, $default:ident, $($variant:ident => ($id:literal, $($copy:literal),+)),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        pub enum $ty {
            $(#[serde(rename = $id)] $variant),+
        }
        impl Default for $ty {
            fn default() -> Self { Self::$default }
        }
        impl $ty {
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];
            pub const DESCRIPTORS: &'static [Descriptor] = &[$(Self::$variant.descriptor()),+];
            pub const fn descriptor(self) -> Descriptor {
                match self { $(Self::$variant => option!($id, $($copy),+)),+ }
            }
        }
    };
}

choices! {
    PrefillMode, Auto,
    Auto => ("auto", "Auto",
        "Picks a chip automatically.",
        "Uses the model’s recommended setup.",
        "Speed depends on the available hardware.",
        "prefill = auto"),
    CpuOnly => ("cpu_only", "CPU only",
        "Reads prompts on the CPU.",
        "Leaves the AI chip free for other apps.",
        "Long prompts may take longer.",
        "prefill = cpu_only"),
    StrictHmx => ("strict_hmx", "AI chip (Exact)",
        "Reads prompts on the AI chip when available.",
        "Speeds up reading without lowering precision.",
        "Needs extra working memory.",
        "prefill = strict_hmx"),
    StrictHybrid => ("strict_hybrid", "AI chip + CPU (Exact)",
        "Shares prompt reading across both chips.",
        "Can speed up long prompts at full precision.",
        "Leaves less CPU time for other apps.",
        "prefill = strict_hybrid"),
    W4a8Hmx => ("w4a8_hmx", "AI chip (Fast)",
        "Uses simpler math for part of the prompt.",
        "Can shorten the wait for the first word.",
        "May change the answer slightly.",
        "prefill = w4a8_hmx"),
    W4a8W8a8Hmx => ("w4a8_w8a8_hmx", "AI chip (extra speed)",
        "Uses simpler math for more of the prompt.",
        "Reads large inputs faster on supported chips.",
        "Can miss fine details in demanding tasks.",
        "prefill = w4a8_w8a8_hmx"),
}
choices! {
    CpuPlacement, Auto,
    Auto => ("auto", "Automatic cores",
        "Lets the engine choose CPU cores.",
        "Adapts to the device.",
        "Fan noise and speed can vary.",
        "placement = auto"),
    Quiet => ("quiet", "Quiet",
        "Leaves CPU capacity for other apps.",
        "Cooler laptop, quieter fans and a smoother desktop.",
        "Peak speed is slightly lower.",
        "placement = quiet"),
    AllCores => ("all_cores", "All CPU cores",
        "Uses all available CPU cores.",
        "Gives replies the most CPU time.",
        "Fans may run louder and battery drains faster.",
        "placement = all_cores"),
}
choices! {
    KvMode, Default,
    Default => ("default", "Standard",
        "Keeps the model’s usual chat memory settings.",
        "Preserves the model’s default quality.",
        "Full precision needs more RAM.",
        "kv_mode = default"),
    Q8 => ("q8", "Compact (8-bit)",
        "Compresses saved chat details.",
        "Uses about half the memory of full precision.",
        "Very small differences are possible.",
        "kv_mode = q8"),
    Q4 => ("q4", "Ultra-compact (4-bit)",
        "Compresses chat details more heavily.",
        "Makes room for longer conversations with less RAM.",
        "Long chats may lose some detail.",
        "kv_mode = q4"),
    NvmePaged => ("nvme_paged", "SSD overflow",
        "Moves older chat details to disk.",
        "Makes room for longer chats within the context limit.",
        "Old turns load more slowly and use disk space.",
        "kv_mode = nvme_paged"),
}

pub const SHARE: Descriptor = option!(
    "multi_stream",
    "Share between apps",
    "Lets chats and coding agents take turns.",
    "Other apps can make progress during a long reply.",
    "A single long reply may finish slightly later.",
    "multi_stream"
);
pub const LATIN: Descriptor = option!(
    "latin_vocab_only",
    "English-only speed boost",
    "Limits which characters the model can write.",
    "Faster English and code replies with less RAM on supported CPUs.",
    "Breaks Chinese, Japanese, Arabic, Cyrillic and some symbols.",
    "latin_vocab_only",
    "Applies even in Exact mode!"
);
pub const LEARN: Descriptor = option!(
    "online_distill",
    "Adapt to my writing",
    "Learns common phrases from your chats on this device.",
    "Replies can get faster over time.",
    "Uses extra memory and keeps learned data on this device until reset.",
    "online_distill",
    "Needs a compatible helper file. Without one, learning is unavailable."
);
pub const UPDATE: Descriptor = option!(
    "auto_check",
    "Automatic update checks",
    "Checks for new releases in the background.",
    "Find out when fixes are available.",
    "Makes occasional network requests.",
    "auto_check"
);
pub const LOGIN_HINT: Descriptor = option!(
    "login_hint_dismissed",
    "Hide startup reminder",
    "Dismisses the suggestion to start at login.",
    "Keeps the home screen clear.",
    "You’ll need to open Settings to find startup options.",
    "login_hint_dismissed"
);
/// A binary preference with its typed storage binding. Adding a switch here
/// supplies the CLI setter and Arcade control together.
pub struct Switch {
    pub info: Descriptor,
    pub reload: bool,
    pub read: fn(&Settings) -> bool,
    pub write: fn(&mut Settings, bool),
}

macro_rules! switch {
    ($field:ident,$info:ident,$reload:literal) => {
        Switch {
            info: $info,
            reload: $reload,
            read: |s| s.$field,
            write: |s, value| s.$field = value,
        }
    };
}
pub const SWITCHES: &[Switch] = &[
    switch!(multi_stream, SHARE, true),
    switch!(latin_vocab_only, LATIN, true),
    switch!(auto_check, UPDATE, false),
    switch!(login_hint_dismissed, LOGIN_HINT, false),
];

pub fn globals() -> impl Iterator<Item = Descriptor> {
    SWITCHES.iter().map(|s| s.info).chain([LEARN])
}

pub fn set_switch(settings: &mut Settings, key: &str, value: &str) -> Result<(), String> {
    let choice = match value {
        "true" | "on" => Some(true),
        "false" | "off" => Some(false),
        "auto" if key == LEARN.id => None,
        _ => return Err(format!("Invalid value for {key}")),
    };
    if key == LEARN.id {
        settings.online_distill = choice;
    } else if let Some(switch) = SWITCHES.iter().find(|s| s.info.id == key) {
        (switch.write)(settings, choice.ok_or("Expected on or off")?);
    } else {
        return Err(format!("Unknown switch {key}"));
    }
    Ok(())
}

// These preferences are managed by the desktop and installer, outside arcade.json.
pub const BACKGROUND: Descriptor = option!(
    "background",
    "Start AI engine at login",
    "Starts the engine now and at login.",
    "Local apps can keep using models after Arcade closes.",
    "The engine can keep using memory in the background.",
    "Login service"
);
pub const OPEN_APP: Descriptor = option!(
    "open_app",
    "Open OXE Arcade at login",
    "Opens the app when you sign in.",
    "Your model controls are ready right away.",
    "Adds a window to your desktop at startup.",
    "Login item"
);
pub const STABLE: Descriptor = option!(
    "stable",
    "Stable (Recommended)",
    "Checks for regular releases.",
    "Get updates after wider testing.",
    "New features arrive later.",
    "--channel stable"
);
pub const DEV: Descriptor = option!(
    "dev",
    "Dev",
    "Checks for development builds.",
    "Try new features earlier.",
    "Updates may be less reliable.",
    "--channel dev"
);
pub const DESKTOP: &[Descriptor] = &[BACKGROUND, OPEN_APP, STABLE, DEV];

pub const ADVERTISE: Descriptor = option!(
    "advertised",
    "Show in client apps",
    "Lists enabled model names for connected apps.",
    "Pick these names in connected coding tools.",
    "Hiding a name can break saved client selections.",
    "advertised"
);
pub const CONTEXT: Descriptor = option!(
    "context_window",
    "Chat length",
    "Sets how much text fits in a conversation.",
    "Larger limits keep more of your project in view.",
    "Larger limits may reserve more memory.",
    "context_window"
);
pub const STREAM: Descriptor = option!(
    "streamed_experts",
    "Low RAM",
    "Loads parts of the model from disk as needed.",
    "Fits larger models in limited RAM.",
    "More disk reads can slow replies.",
    "--streamed-experts"
);
pub const TRUST: Descriptor = option!(
    "fitq_preverified",
    "Fast load",
    "Skips repeated file verification on direct launches.",
    "Starts trusted models sooner.",
    "Damage or changes may go undetected.",
    "oxe serve --fitq-preverified",
    "Only use files you already verified and kept unchanged."
);
pub const PROMPT: Descriptor = option!(
    "a8_verified",
    "Faster prompt reading",
    "Rounds numbers while reading your prompt.",
    "Can shorten the wait before a reply.",
    "Rounding can change the answer.",
    "FITQ2 a8_verified"
);
pub const MODEL_OPTIONS: &[Descriptor] = &[ADVERTISE, CONTEXT, STREAM, TRUST, PROMPT];

pub fn model_help() -> String {
    let mut out = String::new();
    for (section, entries) in [
        ("Model modes", MODES),
        ("Model options", MODEL_OPTIONS),
        ("Reading prompts", PrefillMode::DESCRIPTORS),
        ("Chat memory", KvMode::DESCRIPTORS),
        ("CPU and power", CpuPlacement::DESCRIPTORS),
    ] {
        out.push_str(&format!("\n{section}\n"));
        for d in entries {
            out.push_str(&format!("{d}\n"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complete_and_readable() {
        fn check_lines(lines: &[&str]) {
            for line in lines {
                assert!(!line.trim().is_empty() && line.len() < 100, "{line}");
                for term in [
                    "KV ", "MTP", "Nemo", "FITQ", "GGUF", "VTCM", "HMX", "W4A8", "W8A8",
                ] {
                    assert!(!line.contains(term));
                }
            }
        }
        fn check(d: Descriptor) {
            check_lines(&[d.title, d.summary, d.benefit, d.downside]);
            assert!(!d.id.is_empty() && !d.tech_detail.is_empty());
        }
        for d in MODES
            .iter()
            .chain(MODEL_OPTIONS)
            .chain(DESKTOP)
            .chain(IMAGE_MODES)
            .chain(FORMAT_EXPLANATIONS)
        {
            check(*d);
        }
        let mut titles = std::collections::HashSet::new();
        for d in PrefillMode::DESCRIPTORS
            .iter()
            .chain(CpuPlacement::DESCRIPTORS)
            .chain(KvMode::DESCRIPTORS)
        {
            assert!(titles.insert(d.title));
        }
        let mut settings = Settings::default();
        for d in globals() {
            check(d);
            set_switch(&mut settings, d.id, "on").unwrap();
            assert_eq!(serde_json::json!(settings)[d.id], true);
            assert!(set_switch(&mut settings, d.id, "auto").is_ok() == (d.id == LEARN.id));
        }
        macro_rules! wire {
            ($ty:ident) => {
                for v in $ty::ALL {
                    let d = v.descriptor();
                    check(d);
                    assert_eq!(serde_json::json!(v), d.id);
                }
            };
        }
        assert_eq!(
            serde_json::json!(PrefillMode::ALL),
            serde_json::json!([
                "auto",
                "cpu_only",
                "strict_hmx",
                "strict_hybrid",
                "w4a8_hmx",
                "w4a8_w8a8_hmx"
            ])
        );
        assert_eq!(
            serde_json::json!(KvMode::ALL),
            serde_json::json!(["default", "q8", "q4", "nvme_paged"])
        );
        assert_eq!(
            serde_json::json!(CpuPlacement::ALL),
            serde_json::json!(["auto", "quiet", "all_cores"])
        );
        wire!(PrefillMode);
        wire!(CpuPlacement);
        wire!(KvMode);
        for id in ["strict", "fast", "turbo", "1m"] {
            let descriptor = mode(id).unwrap();
            let tradeoff = mode_tradeoff(id).unwrap();
            check_lines(&[tradeoff.when_to_use, tradeoff.quality, tradeoff.speed]);
            assert!(mode_guide().contains(descriptor.title));
        }
        assert!(mode_tradeoff("unknown").is_none());
        assert!(LATIN.warning.unwrap().contains("Exact"));
    }
}
