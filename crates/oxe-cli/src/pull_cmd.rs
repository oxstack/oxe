use crate::{download::Weight, hf, models_cmd};
use oxe_control::catalog::{automatic_presets, cartridge, recommended, CATALOG};
use std::path::{Path, PathBuf};
use std::time::Duration;

const HELP: &str =
    "usage: oxe pull <auto|qwen4|minicpm5|nanbeige|flux|hf:owner/repo[:quant_or_file_or_mlx]> [--dry-run]
       oxe pull --list
Preview presets include qwen4-gsq-q3-k, qwen4-gsq-q3-k-xxs and qwen4-gsq-q4-k-s.
Options: --dir DIR (model root), --config PATH (models.toml), --base-url URL (Hub mirror)
Use :mlx, :fitq2, :fitq1 or :filename.fitq to override GGUF selection.
FITQ: --streamed-experts [--hot-experts-bytes N], --multimodal, --draft-model PATH.
auto picks the largest preset for detected RAM. Rerun interrupted pulls to resume.";
const HUB: &str = "https://huggingface.co";
const WEIGHTS: &[(&str, &str, &str, u64)] = include!(concat!(env!("OUT_DIR"), "/weights.rs"));
// SHA-256 and size from the LFS metadata at each pinned Hub revision.
const KLEIN: &[(&str, &str, u64)] = &[
    ("unsloth/FLUX.2-klein-4B-GGUF/resolve/a09d5bb51ac4000ccd9643d10e9db3ed14200508/flux-2-klein-4b-Q8_0.gguf",
     "24a812e8f9b640e21c784164ea48571d8017ca22873696f4badeeabb006d509c", 4300644928),
    ("unsloth/Qwen3-4B-GGUF/resolve/22c9fc8a8c7700b76a1789366280a6a5a1ad1120/Qwen3-4B-Q8_0.gguf",
     "eed555233267a33c7e8ee31682762cc7751b3f6d224039086e0e846f05fffa5d", 4280405792),
    ("unsloth/FLUX.2-VAE/resolve/bda21a63a9d498e7e718221c75f0a7fed443369f/split_files/vae/flux2-vae.safetensors",
     "d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5", 336213556),
];

// Opt-in only. Never add these to the RAM-based automatic selection.
const GSQ_REPO: &str = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF";
const GSQ_REV: &str = "38e9fe264223145a2c0b52e77d569da0a1161e9f";
const GSQ: &[(&str, &str, &str, u64)] = &[
    (
        "qwen4-gsq-q3-k",
        "Q3_K",
        "9dfb9b4696d471f16497e8053fd209550858f3dd64ebee7e2572a6e76cfc54f5",
        16614736160,
    ),
    (
        "qwen4-gsq-q3-k-xxs",
        "Q3_K_XXS",
        "34b840dd43e0fe8a261718571c7e0d114a201cdf2369e2bdbe492ee292d1a6fe",
        14460526880,
    ),
    (
        "qwen4-gsq-q4-k-s",
        "Q4_K_S",
        "1176f80cdc04a581ce8490405217ee98112fd96fec488d02d8bd6d4f4390f374",
        20924383520,
    ),
];

fn gsq_id(spec: &str) -> Option<&'static str> {
    let quant = spec
        .strip_prefix("hf:")
        .and_then(|s| s.strip_prefix(GSQ_REPO))
        .and_then(|s| s.strip_prefix(':'));
    GSQ.iter()
        .find(|(id, q, ..)| spec == *id || quant.is_some_and(|s| s.eq_ignore_ascii_case(q)))
        .map(|v| v.0)
}

fn link_ple(table: &Path, target: &Path) -> Result<(), String> {
    let first = target
        .file_name()
        .and_then(|s| s.to_str())
        .and_then(|s| s.strip_suffix("-00001-of-00002.gguf"))
        .ok_or("invalid GSQ shard")?;
    let second = target.with_file_name(format!("{first}-00002-of-00002.gguf"));
    // Never overwrite an existing second shard, even if the name matches.
    match std::fs::hard_link(table, &second) {
        Ok(()) => Ok(()),
        #[cfg(unix)]
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            use std::os::unix::fs::MetadataExt;
            let identity = |p: &Path| {
                p.symlink_metadata()
                    .map(|m| (m.dev(), m.ino()))
                    .map_err(|e| e.to_string())
            };
            if identity(table)? == identity(&second)? {
                Ok(())
            } else {
                Err(format!("conflicting PLE shard {}", second.display()))
            }
        }
        Err(e) => Err(format!("linking BF16 PLE {}: {e}", second.display())),
    }
}

pub fn alias(spec: &str) -> Result<&str, String> {
    if let Some(id) = gsq_id(spec) {
        return Ok(id);
    }
    if spec != "auto" {
        return Ok(spec);
    }
    let ram = server::cache::meminfo()
        .0
        .ok_or("cannot detect RAM, choose a preset")?
        >> 30;
    recommended(ram)
        .map(|c| c.id)
        .ok_or_else(|| "auto requires at least 8 GiB RAM".to_string())
}

pub fn curated(id: &str) -> bool {
    gsq_id(id).is_some() || id.starts_with("hf:") || automatic_presets().any(|(c, _)| c.id == id)
}

fn preset(base: &str, id: &str) -> Vec<Weight> {
    if id == "flux2-klein" {
        return KLEIN
            .iter()
            .map(|&(path, sha, size)| Weight {
                url: format!("{base}/{path}"),
                sha: Some(sha.into()),
                size: Some(size),
            })
            .collect();
    }
    if let Some((_, q, sha, size)) = GSQ.iter().find(|p| p.0 == id) {
        let root = format!("{base}/{GSQ_REPO}/resolve/{GSQ_REV}");
        return vec![
            Weight {
                url: format!("{root}/Qwen4-35B-A3B-GSQ-RCO-{q}-00001-of-00002.gguf"),
                sha: Some(sha.to_string()),
                size: Some(*size),
            },
            Weight {
                url: format!("{root}/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"),
                sha: Some(
                    "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49".into(),
                ),
                size: Some(40960917696),
            },
        ];
    }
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
    if let Some(c) = cartridge(id).filter(|c| c.kind == "image") {
        println!(
            "{}  {} · {} · ~{} GiB RAM",
            c.id,
            c.name,
            c.summary,
            c.estimate.resident_mib.div_ceil(1024)
        );
    } else if let Some((c, plan)) = automatic_presets().find(|(c, _)| c.id == id) {
        let (ram, disk, draft) = (plan.min_ram_gib, plan.disk_gib, c.draft.unwrap_or_default());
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
    let mut extra = Vec::new();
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
            "--streamed-experts" | "--multimodal" => extra.push(arg.clone()),
            "--hot-experts-bytes" | "--draft-model" => {
                extra.extend([arg.clone(), value()?.clone()])
            }
            "--base-url" => base = value()?.trim_end_matches('/'),
            "--config" => config = value()?.into(),
            "--dir" => dir = value()?.into(),
            s if !s.starts_with('-') && spec.is_none() => spec = Some(s),
            _ => return Err(format!("unexpected {arg}\n{HELP}")),
        }
    }
    if list || dry && spec.is_none() {
        for id in CATALOG.iter().filter_map(|c| c.pull_spec) {
            describe(id, &preset(base, id));
        }
        return Ok(());
    }
    let spec = alias(spec.ok_or(HELP)?)?;
    let spec = cartridge(spec).and_then(|c| c.pull_spec).unwrap_or(spec);
    pull(spec, base, dir, &config, dry, None, extra)
}

pub fn install(id: &str, config: &Path) -> Result<(), String> {
    pull(id, HUB, root(), config, false, Some(id), vec![])
}

fn pull(
    spec: &str,
    base: &str,
    dir: PathBuf,
    config: &Path,
    dry: bool,
    run_id: Option<&str>,
    mut extra: Vec<String>,
) -> Result<(), String> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .https_only(base.starts_with("https://"))
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_per_read(Some(Duration::from_secs(120)))
        .http_status_as_error(false)
        .build()
        .into();
    let spec = gsq_id(spec).unwrap_or(spec);
    let (id, mut files) = if let Some(repo) = spec.strip_prefix("hf:") {
        hf::resolve(&agent, base, repo)?
    } else if spec == "flux2-klein" || curated(spec) {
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
    let v1 = files.iter().any(|w| w.name().ends_with(".fitq"));
    let v2 = files
        .iter()
        .any(|w| w.name() == oxe_control::checkpoint::MANIFEST);
    let checkpoint = v2 || (!v1 && files.iter().any(|w| w.name() == "config.json"));
    if checkpoint || v1 {
        hf::prepare_checkpoint(&agent, &dir, &mut files)?;
    }
    let paired = cartridge(spec)
        .and_then(|c| c.auto_pull.as_ref())
        .is_some_and(|p| p.separate_draft);
    let (target, draft) = if gsq_id(spec).is_some() {
        let shared = dir.parent().unwrap().join("qwen4-gsq-ple");
        std::fs::create_dir_all(&shared).map_err(|e| e.to_string())?;
        let target = files[0]
            .fetch(&agent, &dir, 1, 2)
            .map_err(|e| e.to_string())?;
        let table = files[1]
            .fetch(&agent, &shared, 2, 2)
            .map_err(|e| e.to_string())?;
        link_ple(&table, &target)?;
        (target, None)
    } else {
        crate::download::fetch_set(&agent, &dir, &files, paired).map_err(|e| e.to_string())?
    };
    if spec == "flux2-klein" {
        eprintln!("Registering {id}");
        return models_cmd::register_klein(
            config,
            image_flow::images::klein_manifest(serde_json::json!({
                "architecture": "flux2-klein",
                "transformer": target,
                "text_encoder": dir.join(files[1].name()),
                "vae": dir.join(files[2].name()),
            })),
        );
    }
    let (id, target) = if checkpoint {
        (spec, dir)
    } else {
        (run_id.unwrap_or(&id), target)
    };
    if (v1 || v2)
        && oxe_control::checkpoint::inspect(&target)
            .map_err(|e| e.to_string())?
            .is_some_and(|c| c.dflash2)
    {
        eprintln!("Installed FITQ DFlash2 companion; register the matching target to pair it");
        return Ok(());
    }
    let draft = draft
        .as_ref()
        .map(|p| p.to_str().ok_or("invalid draft path"))
        .transpose()?;
    let ctx = oxe_control::catalog::CATALOG
        .iter()
        .find(|entry| entry.kind == "text" && entry.pull_spec == Some(id))
        .map(|entry| entry.estimate.context);
    eprintln!("Registering {id}");
    extra.extend(["--oxe-npu-prefill".into(), "auto".into()]);
    models_cmd::register(config, id, &target, ctx, &extra, draft, None)?;
    eprintln!(
        "Registered {id} in {}. Chat with: oxe run {id}",
        config.display()
    );
    Ok(())
}

#[test]
fn gsq_verified_shared_shard() {
    let dir = tempfile::tempdir().unwrap();
    let table = dir.path().join("table");
    std::fs::write(&table, b"one").unwrap();
    for &(id, q, ..) in GSQ {
        assert!(oxe_control::catalog::CATALOG.iter().any(|c| c.id == id));
        assert_eq!(alias(&format!("hf:{GSQ_REPO}:{q}")).unwrap(), id);
        let files = preset(HUB, id);
        assert_eq!(files.len(), 2);
        assert!(files.iter().all(|w| w.sha.as_ref().unwrap().len() == 64));
        let first = dir.path().join(files[0].name());
        link_ple(&table, &first).unwrap();
        link_ple(&table, &first).unwrap();
        let conflict = dir.path().join("other");
        std::fs::write(&conflict, b"two").unwrap();
        assert!(link_ple(&conflict, &first).is_err());
    }
    assert_eq!(alias("qwen4").unwrap(), "qwen4");
}

#[test]
fn bootstrap_preset_parity() {
    // The standalone installer must choose a download before oxe exists.
    let installer = include_str!("../../../install.sh");
    for (c, plan) in automatic_presets() {
        let kb = plan.min_ram_gib * 1048576;
        assert!(installer.contains(&format!(
            "\"$kb\" -ge {kb} ]; then\n        recommended={}",
            c.id
        )));
        assert_eq!(preset(HUB, c.id).len(), 2);
    }
    for (id, ..) in WEIGHTS {
        assert!(cartridge(id).unwrap().auto_pull.is_some());
    }
}
