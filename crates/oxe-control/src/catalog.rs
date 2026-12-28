use crate::admission::Estimate;
use serde::{Deserialize, Serialize};

/// Metadata for an installed public route. Aliases are arbitrary user IDs.
#[derive(Debug, Serialize, Deserialize)]
pub struct ModelRoute<'a> {
    pub base_id: &'a str,
    pub mode: &'a str,
    pub kind: &'a str,
}

impl ModelRoute<'_> {
    pub fn strict_text(&self) -> bool {
        !self.base_id.is_empty() && self.mode == "strict" && self.kind == "text"
    }

    pub fn playground_text(&self) -> bool {
        self.selectable_text()
            || (!self.base_id.is_empty() && self.kind == "text" && self.mode == "turbo")
    }
    /// Text routes eligible for automatic selection by coding agents.
    pub fn selectable_text(&self) -> bool {
        self.explicit_text() && matches!(self.mode, "strict" | "fast")
    }

    /// Text routes a user can explicitly select by ID.
    pub fn explicit_text(&self) -> bool {
        !self.base_id.is_empty()
            && self.kind == "text"
            && matches!(self.mode, "strict" | "fast" | "turbo" | "1m")
    }
}

#[test]
fn explicit_text_accepts_all_known_text_modes() {
    let mut route = ModelRoute {
        base_id: "demo",
        mode: "strict",
        kind: "text",
    };
    for mode in ["strict", "fast", "turbo", "1m"] {
        route.mode = mode;
        assert!(route.explicit_text());
        assert_eq!(route.selectable_text(), matches!(mode, "strict" | "fast"));
    }
    route.mode = "other";
    assert!(!route.explicit_text());
    route.mode = "fast";
    route.kind = "image";
    assert!(!route.explicit_text());
    route.kind = "text";
    route.base_id = "";
    assert!(!route.explicit_text());
}

#[test]
fn selectable_text_allows_strict_and_fast_only() {
    assert!(ModelRoute {
        base_id: "demo",
        mode: "turbo",
        kind: "text"
    }
    .playground_text());
    assert!(!ModelRoute {
        base_id: "demo",
        mode: "turbo",
        kind: "image"
    }
    .playground_text());
    assert!(ModelRoute {
        base_id: "nano",
        mode: "strict",
        kind: "text",
    }
    .selectable_text());
    assert!(ModelRoute {
        base_id: "nano",
        mode: "fast",
        kind: "text",
    }
    .selectable_text());
    assert!(!ModelRoute {
        base_id: "nano",
        mode: "turbo",
        kind: "text",
    }
    .selectable_text());
    assert!(!ModelRoute {
        base_id: "art",
        mode: "fast",
        kind: "image",
    }
    .selectable_text());
    assert!(!ModelRoute {
        base_id: "voice",
        mode: "strict",
        kind: "audio",
    }
    .selectable_text());
}

#[derive(Debug, Serialize)]
pub struct AutoPull {
    pub min_ram_gib: u64,
    pub disk_gib: u32,
    pub separate_draft: bool,
}

#[derive(Debug, Serialize)]
pub struct Cartridge {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auto_pull: Option<AutoPull>,
    pub id: &'static str,
    pub name: &'static str,
    pub kind: &'static str,
    pub summary: &'static str,
    pub supports_edit: bool,
    pub supports_turbo: bool,
    pub pull_spec: Option<&'static str>,
    pub draft: Option<&'static str>,
    pub estimate: Estimate,
}

// Planning estimates for quantized weights, not measured peaks or launch admission.
pub const CATALOG: &[Cartridge] = &[
    Cartridge {
        id: "qwen4",
        auto_pull: Some(AutoPull {
            min_ram_gib: 30,
            disk_gib: 32,
            separate_draft: false,
        }),
        summary: "One file with a built-in helper · 34 GB on disk",
        supports_edit: false,
        supports_turbo: true,
        pull_spec: Some("qwen4"),
        name: "Qwen4-35B-A3B",
        kind: "text",
        draft: Some("single-file built-in blk.40 MTP + SAM"),
        estimate: Estimate {
            resident_mib: 22528,
            draft_mib: 0,
            kv_mib: 4096,
            context: 65536,
        },
    },
    Cartridge {
        id: "qwen4-gsq-q3-k",
        auto_pull: None,
        summary: "Built-in helper and shared files",
        supports_edit: false,
        supports_turbo: true,
        pull_spec: Some("qwen4-gsq-q3-k"),
        name: "Qwen4-35B-A3B-GSQ-RCO-Q3_K",
        kind: "text",
        draft: Some("built-in MTP + SAM, shared BF16 PLE"),
        estimate: Estimate {
            resident_mib: 15846,
            draft_mib: 0,
            kv_mib: 4096,
            context: 65536,
        },
    },
    Cartridge {
        id: "qwen4-gsq-q3-k-xxs",
        auto_pull: None,
        summary: "About 55 GB on disk including 41 GB of shared files",
        supports_edit: false,
        supports_turbo: true,
        pull_spec: Some("qwen4-gsq-q3-k-xxs"),
        name: "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS",
        kind: "text",
        draft: Some("built-in MTP + SAM, shared BF16 PLE"),
        estimate: Estimate {
            resident_mib: 13791,
            draft_mib: 0,
            kv_mib: 4096,
            context: 65536,
        },
    },
    Cartridge {
        id: "qwen4-gsq-q4-k-s",
        auto_pull: None,
        summary: "Built-in helper and shared files",
        supports_edit: false,
        supports_turbo: true,
        pull_spec: Some("qwen4-gsq-q4-k-s"),
        name: "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S",
        kind: "text",
        draft: Some("built-in MTP + SAM, shared BF16 PLE"),
        estimate: Estimate {
            resident_mib: 19956,
            draft_mib: 0,
            kv_mib: 4096,
            context: 65536,
        },
    },
    Cartridge {
        id: "minicpm5",
        auto_pull: Some(AutoPull {
            min_ram_gib: 15,
            disk_gib: 10,
            separate_draft: true,
        }),
        summary: "Separate helper for faster replies",
        supports_edit: false,
        supports_turbo: true,
        pull_spec: Some("minicpm5"),
        name: "MiniCPM5-15B",
        kind: "text",
        draft: Some("DSpark"),
        estimate: Estimate {
            resident_mib: 9728,
            draft_mib: 823,
            kv_mib: 1024,
            context: 16384,
        },
    },
    Cartridge {
        id: "nanbeige",
        auto_pull: Some(AutoPull {
            min_ram_gib: 8,
            disk_gib: 4,
            separate_draft: true,
        }),
        summary: "Small chat model with a separate helper",
        supports_edit: false,
        supports_turbo: true,
        pull_spec: Some("nanbeige"),
        name: "Nanbeige4.3-3B",
        kind: "text",
        draft: Some("DFlash2"),
        estimate: Estimate {
            resident_mib: 3072,
            draft_mib: 1024,
            kv_mib: 512,
            context: 4096,
        },
    },
    Cartridge {
        id: "flux2-klein",
        auto_pull: None,
        summary: "Generate images · 8.92 GB on disk",
        supports_edit: false,
        supports_turbo: true,
        pull_spec: Some("flux2-klein"),
        name: "FLUX.2 Klein",
        kind: "image",
        draft: None,
        estimate: Estimate {
            // Match image inspection: ceil(Q8_0 transformer GiB) + 8 GiB.
            resident_mib: 13 * 1024,
            draft_mib: 0,
            kv_mib: 0,
            context: 0,
        },
    },
    Cartridge {
        id: "ideogram",
        auto_pull: None,
        summary: "Generate and edit · oxe image add PATH",
        supports_edit: true,
        supports_turbo: true,
        pull_spec: None,
        name: "Ideogram 4.6",
        kind: "image",
        draft: None,
        estimate: Estimate {
            resident_mib: 20480,
            draft_mib: 0,
            kv_mib: 0,
            context: 0,
        },
    },
    Cartridge {
        id: "nano",
        auto_pull: None,
        name: "Mistral 5 Nano-95B",
        kind: "text",
        summary: "Local checkpoint · oxe models add PATH",
        supports_edit: false,
        supports_turbo: true,
        pull_spec: None,
        draft: None,
        estimate: Estimate {
            resident_mib: 24576,
            draft_mib: 0,
            kv_mib: 94,
            context: 8192,
        },
    },
    Cartridge {
        id: "qwen4-fitq2",
        auto_pull: None,
        name: "Qwen4-35B FITQ2",
        kind: "text",
        summary: "Local checkpoint · oxe models add PATH",
        supports_edit: false,
        supports_turbo: true,
        pull_spec: None,
        draft: None,
        estimate: Estimate {
            resident_mib: 18432,
            draft_mib: 0,
            kv_mib: 140,
            context: 16384,
        },
    },
    Cartridge {
        id: "minicpm5-fitq2",
        auto_pull: None,
        name: "MiniCPM5-15B FITQ2",
        kind: "text",
        summary: "Local checkpoint · oxe models add PATH",
        supports_edit: false,
        supports_turbo: true,
        pull_spec: None,
        draft: None,
        estimate: Estimate {
            resident_mib: 9728,
            draft_mib: 0,
            kv_mib: 1024,
            context: 16384,
        },
    },
];

#[derive(Debug, Serialize)]
pub struct HubCandidates {
    pub spec: String,
    pub gguf: Vec<String>,
    pub mlx: Option<String>,
    pub fitq2: Option<String>,
    pub fitq1: Vec<String>,
}

/// Inspect a Hub file listing without trusting URLs, revisions or path traversal.
pub fn inspect(url: &str, files: &[&str]) -> Option<HubCandidates> {
    let repo = url
        .strip_prefix("https://huggingface.co/")
        .or_else(|| url.strip_prefix("hf:"))?
        .trim_end_matches('/');
    let (owner, name) = repo.split_once('/')?;
    let valid = |s: &str| {
        !s.is_empty()
            && s.len() <= 96
            && !s.starts_with('.')
            && !s.contains("..")
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))
    };
    if !valid(owner) || !valid(name) {
        return None;
    }
    let spec = format!("hf:{repo}");
    let gguf = files
        .iter()
        .filter(|f| f.ends_with(".gguf") && f.split('/').all(valid))
        .map(|f| format!("{spec}:{f}"))
        .collect();
    let tensors = files
        .iter()
        .any(|f| valid(f) && f.ends_with(".safetensors"));
    let manifest = files.contains(&crate::checkpoint::MANIFEST);
    let mlx =
        (tensors && !manifest && files.contains(&"config.json")).then(|| format!("{spec}:mlx"));
    let fitq2 = (manifest && tensors).then(|| format!("{spec}:fitq2"));
    let fitq1 = files
        .iter()
        .filter(|f| valid(f) && f.ends_with(".fitq"))
        .map(|f| format!("{spec}:{f}"))
        .collect();
    Some(HubCandidates {
        spec,
        gguf,
        mlx,
        fitq1,
        fitq2,
    })
}

#[test]
fn hub_candidates() {
    let c = inspect(
        "https://huggingface.co/org/model/",
        &["q.gguf", "../bad.gguf", "config.json", "model.safetensors"],
    )
    .unwrap();
    assert_eq!(c.spec, "hf:org/model");
    assert_eq!(c.gguf, ["hf:org/model:q.gguf"]);
    assert_eq!(c.mlx.unwrap(), "hf:org/model:mlx");
    assert!(inspect("https://huggingface.co/org/model/tree/main", &[]).is_none());
}

/// Legacy servers omit mode metadata. Keep their plain text routes selectable,
/// but never treat the missing metadata as confirmation for strict integrations.
pub fn visible_text(id: &str, mode: Option<&str>) -> bool {
    !id.is_empty()
        && matches!(mode, None | Some("strict"))
        && !id.ends_with(":fast")
        && !id.ends_with(":turbo")
}

#[test]
fn relaxed_text_aliases_are_not_choices() {
    assert!(visible_text("local", None));
    assert!(visible_text("local", Some("strict")));
    for mode in ["fast", "turbo"] {
        assert!(!visible_text("custom", Some(mode)));
        assert!(!visible_text(&format!("local:{mode}"), None));
    }
}

/// File presence only. The engine checks compatibility when loading a sidecar.
pub fn stq_sidecar_bytes(model: &std::path::Path) -> Option<u64> {
    stq_sidecar(model, false).map(|(_, bytes)| bytes)
}

pub fn stq_sidecar(model: &std::path::Path, nemo: bool) -> Option<(&'static str, u64)> {
    let directory = model.is_dir();
    let stem = if directory {
        model.join("model")
    } else {
        model.to_owned()
    };
    let extensions: &[&str] = if directory || nemo {
        &["oxq2h", "oxstq"]
    } else {
        &["oxqstq", "oxstq"]
    };
    extensions.iter().find_map(|&ext| {
        let meta = stem.with_extension(ext).metadata().ok()?;
        meta.is_file().then_some((ext, meta.len()))
    })
}

#[test]
fn sidecar_metadata_prefers_qwen_file_and_skips_directories() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.gguf");
    std::fs::write(&model, []).unwrap();
    assert_eq!(stq_sidecar_bytes(&model), None);
    let standard = model.with_extension("oxstq");
    std::fs::create_dir(&standard).unwrap();
    assert_eq!(stq_sidecar_bytes(&model), None);
    std::fs::write(model.with_extension("oxqstq"), [1, 2]).unwrap();
    assert_eq!(stq_sidecar_bytes(&model), Some(2));
    std::fs::remove_dir(&standard).unwrap();
    std::fs::write(standard, [1]).unwrap();
    assert_eq!(stq_sidecar(&model, true), Some(("oxstq", 1)));
    assert_eq!(stq_sidecar(&model, false), Some(("oxqstq", 2)));
    assert_eq!(stq_sidecar_bytes(dir.path()), Some(1));
    std::fs::write(model.with_extension("oxq2h"), [1, 2, 3]).unwrap();
    assert_eq!(stq_sidecar(&model, true), Some(("oxq2h", 3)));
    std::fs::remove_file(model.with_extension("oxq2h")).unwrap();
    std::fs::remove_file(model.with_extension("oxqstq")).unwrap();
    assert_eq!(stq_sidecar_bytes(&model), Some(1));
    assert_eq!(stq_sidecar_bytes(dir.path()), Some(1));
}

#[test]
fn fitq_hub_candidates_do_not_masquerade_as_mlx() {
    let entry = inspect(
        "hf:org/model",
        &[
            "fitq_manifest.json",
            "core.safetensors",
            "config.json",
            "tokenizer.json",
            "model.fitq",
            "../bad.fitq",
            "cuteafd.json",
            "reply-ref-1.safetensors",
        ],
    )
    .unwrap();
    assert_eq!(entry.fitq2.as_deref(), Some("hf:org/model:fitq2"));
    assert_eq!(entry.fitq1, ["hf:org/model:model.fitq"]);
    assert_eq!(entry.mlx, None);
}

pub fn automatic_presets() -> impl Iterator<Item = (&'static Cartridge, &'static AutoPull)> {
    CATALOG
        .iter()
        .filter_map(|c| Some((c, c.auto_pull.as_ref()?)))
}

pub fn recommended(ram_gib: u64) -> Option<&'static Cartridge> {
    automatic_presets()
        .filter(|(_, p)| ram_gib >= p.min_ram_gib)
        .max_by_key(|(_, p)| p.min_ram_gib)
        .map(|(c, _)| c)
}

#[test]
fn automatic_pull_boundaries_exclude_previews() {
    for (ram, id) in [
        (7, None),
        (8, Some("nanbeige")),
        (15, Some("minicpm5")),
        (30, Some("qwen4")),
        (128, Some("qwen4")),
    ] {
        assert_eq!(recommended(ram).map(|c| c.id), id);
    }
    for (c, _) in automatic_presets() {
        assert_eq!(c.pull_spec, Some(c.id));
    }
}

/// Only resolve download names here. Installed route aliases are user-defined.
pub fn cartridge(spec: &str) -> Option<&'static Cartridge> {
    let id = match spec {
        "flux" | "flux-klein" => "flux2-klein",
        id => id,
    };
    CATALOG.iter().find(|c| c.id == id)
}
