use crate::{download::Weight, hf, models_cmd};
use std::path::{Path, PathBuf};
use std::time::Duration;

const HELP: &str =
    "usage: oxe pull <auto|qwen4|minicpm5|nanbeige|hf:owner/repo[:quant_or_file_or_mlx]> [--dry-run]
       oxe pull --list
Options: --dir DIR (model root), --config PATH (models.toml), --base-url URL (Hub mirror)
Use hf:owner/repo:mlx to select a checkpoint even when a GGUF matches.
auto picks the largest preset for detected RAM. Rerun interrupted pulls to resume.";
const HUB: &str = "https://huggingface.co";
const WEIGHTS: &[(&str, &str, &str, u64)] = include!(concat!(env!("OUT_DIR"), "/weights.rs"));
const PRESETS: [(&str, u64, u32, &str); 3] = [
    (
        "qwen4",
        30,
        32,
        "built-in blk.40 MTP + SAM (no companion required)",
    ),
    ("minicpm5", 15, 10, "companion DSpark"),
    ("nanbeige", 8, 4, "companion DFlash2 Q4_K_M"),
];

pub fn alias(spec: &str) -> Result<&str, String> {
    if spec != "auto" {
        return Ok(spec);
    }
    let ram = server::cache::meminfo()
        .0
        .ok_or("cannot detect RAM, choose a preset")?
        >> 30;
    PRESETS
        .iter()
        .find(|p| ram >= p.1)
        .map(|p| p.0)
        .ok_or_else(|| "auto requires at least 8 GiB RAM".to_string())
}

pub fn curated(id: &str) -> bool {
    id.starts_with("hf:") || PRESETS.iter().any(|p| p.0 == id)
}

fn preset(base: &str, id: &str) -> Vec<Weight> {
    WEIGHTS
        .iter()
        .filter(|w| w.0 == id)
        .map(|(_, sha, path, size)| Weight {
            url: format!("{base}/{path}"),
            sha: Some(sha.to_string()),
            size: Some(*size),
        })
        .collect()
}

fn describe(id: &str, files: &[Weight]) {
    if let Some((_, ram, disk, draft)) = PRESETS.iter().find(|p| p.0 == id) {
        println!("{id}  RAM >= {ram} GiB  allow ~{disk} GiB disk  {draft}");
    } else {
        println!("{id}")
    }
    for w in files {
        println!(
            "  {}{}",
            w.url,
            w.size.map(|n| format!(" ({n} bytes)")).unwrap_or_default()
        )
    }
}

fn root() -> PathBuf {
    let env = |k| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    env("OXE_MODELS_DIR")
        .or_else(|| env("OXE_MODEL_DIR"))
        .unwrap_or_else(|| {
            env("XDG_DATA_HOME")
                .unwrap_or_else(|| env("HOME").unwrap_or_default().join(".local/share"))
                .join("oxe/models")
        })
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut dir = root();
    let mut config = models_cmd::default_config_path();
    let mut base = HUB;
    let mut spec = None;
    let mut list = false;
    let mut dry = false;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--list" => list = true,
            "--dry-run" => dry = true,
            "--base-url" => base = value()?.trim_end_matches('/'),
            "--config" => config = value()?.into(),
            "--dir" => dir = value()?.into(),
            s if !s.starts_with('-') && spec.is_none() => spec = Some(s),
            _ => return Err(format!("unexpected {arg}\n{HELP}")),
        }
    }
    if list || dry && spec.is_none() {
        for (id, ..) in PRESETS {
            describe(id, &preset(base, id))
        }
        return Ok(());
    }
    let spec = alias(spec.ok_or(HELP)?)?;
    pull(spec, base, dir, &config, dry, None)
}

pub fn install(id: &str, config: &Path) -> Result<(), String> {
    pull(id, HUB, root(), config, false, Some(id))
}

fn pull(
    spec: &str,
    base: &str,
    dir: PathBuf,
    config: &Path,
    dry: bool,
    run_id: Option<&str>,
) -> Result<(), String> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .https_only(base.starts_with("https://"))
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_per_read(Some(Duration::from_secs(120)))
        .http_status_as_error(false)
        .build()
        .into();
    let (id, mut files) = if let Some(repo) = spec.strip_prefix("hf:") {
        hf::resolve(&agent, base, repo)?
    } else if curated(spec) {
        (spec.to_owned(), preset(base, spec))
    } else {
        return Err(format!("unknown model {spec}\n{HELP}"));
    };
    let dir = std::path::absolute(dir.join(&id)).map_err(|e| e.to_string())?;
    if dry {
        describe(&id, &files);
        println!("Destination: {}", dir.display());
        return Ok(());
    }
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let checkpoint = files.iter().any(|w| w.name() == "config.json");
    if checkpoint {
        hf::prepare_checkpoint(&agent, &dir, &mut files)?;
    }
    let paired = matches!(spec, "minicpm5" | "nanbeige");
    let (target, draft) =
        crate::download::fetch_set(&agent, &dir, &files, paired).map_err(|e| e.to_string())?;
    let (id, target) = if checkpoint {
        (spec, dir)
    } else {
        (run_id.unwrap_or(&id), target)
    };
    let draft = draft
        .as_ref()
        .map(|p| p.to_str().ok_or("invalid draft path"))
        .transpose()?;
    let ctx = match id {
        "qwen4" => Some(65536),
        "minicpm5" => Some(16384),
        "nanbeige" => Some(4096),
        _ => None,
    };
    models_cmd::register(config, id, &target, ctx, Some("auto"), draft, None)?;
    eprintln!(
        "Registered {id} in {}. Chat with: oxe run {id}",
        config.display()
    );
    Ok(())
}
