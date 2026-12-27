//! Native FITQ discovery. A manifest takes precedence over HF sidecars.
use fitq::{container_v1::Container, container_v2::Folder};
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::HashSet,
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
};

pub const MANIFEST: &str = "fitq_manifest.json";

#[derive(Clone, Debug, Default)]
pub struct Checkpoint {
    pub format: String,
    pub architecture: String,
    pub config_sha256: Option<String>,
    pub dflash2: bool,
    pub a8_block_size: Option<usize>,
    pub disk_bytes: u64,
    pub experts_bytes: u64,
    pub vision_bytes: u64,
    pub ple_bytes: u64,
    pub mtp_bytes: u64,
    pub attention_shape: Option<(u64, u64, u64)>,
}

#[derive(Deserialize)]
pub struct DownloadShard {
    pub file: String,
    pub bytes: u64,
    pub sha256: String,
    #[serde(default)]
    group: String,
}

fn digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Only use safe, unique filenames from untrusted Hub metadata. Full native
/// validation runs on the installed manifest before registration.
pub fn download_shards(data: &[u8]) -> io::Result<Vec<DownloadShard>> {
    #[derive(Deserialize)]
    struct Manifest {
        meta: Meta,
    }
    #[derive(Deserialize)]
    struct Meta {
        shards: Vec<DownloadShard>,
    }
    let shards = serde_json::from_slice::<Manifest>(data)?.meta.shards;
    let mut names = HashSet::new();
    if shards.is_empty()
        || shards.len() > 4096
        || shards.iter().any(|s| {
            !s.file.ends_with(".safetensors")
                || s.file.starts_with('-')
                || matches!(s.file.as_str(), ".safetensors" | "..safetensors")
                || !s
                    .file
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
                || !names.insert(&s.file)
                || !digest(&s.sha256)
                || s.bytes == 0
        })
    {
        return Err(io::Error::other("invalid FITQ shard list"));
    }
    Ok(shards)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeFamily {
    Qwen,
    Mini,
    Nano,
}

impl Checkpoint {
    pub fn native_family(&self) -> Option<NativeFamily> {
        if self.format != "fitq2" || self.dflash2 {
            return None;
        }
        Some(match self.architecture.as_str() {
            "qwen4_moe" | "Qwen4MoeForCausalLM" => NativeFamily::Qwen,
            "minicpm5_moe" | "MiniCPM5MoEForCausalLM" => NativeFamily::Mini,
            "nemotron_h"
            | "nemotron_h_moe"
            | "nemochonk"
            | "nemochonk_nano"
            | "NemotronHForCausalLM" => NativeFamily::Nano,
            _ => return None,
        })
    }

    pub fn matches_draft(&self, draft: &Self) -> bool {
        !self.dflash2
            && draft.dflash2
            && self.config_sha256.is_some()
            && self.config_sha256 == draft.config_sha256
    }
    fn new(meta: &Value, format: &str) -> io::Result<Self> {
        let hash = meta
            .get("config_sha256")
            .filter(|v| !v.is_null())
            .map(|v| {
                v.as_str()
                    .filter(|s| digest(s))
                    .map(str::to_ascii_lowercase)
                    .ok_or_else(|| io::Error::other("invalid FITQ config_sha256"))
            })
            .transpose()?;
        let architecture = meta["architecture"]
            .as_str()
            .or_else(|| meta["model_type"].as_str())
            .or_else(|| meta["config"]["model_type"].as_str())
            .unwrap_or("unknown");
        Ok(Self {
            format: format.into(),
            architecture: architecture.into(),
            attention_shape: {
                let config = &meta["config"];
                let dim = |key: &str, limit: u64| -> io::Result<Option<u64>> {
                    let Some(value) = config
                        .get(key)
                        .or_else(|| meta.get(key))
                        .filter(|v| !v.is_null())
                    else {
                        return Ok(None);
                    };
                    value
                        .as_u64()
                        .filter(|d| (1..=limit).contains(d))
                        .map(Some)
                        .ok_or_else(|| io::Error::other("invalid FITQ attention dimensions"))
                };
                if architecture.starts_with("minicpm") {
                    Some((
                        dim("num_hidden_layers", 1024)?.unwrap_or(28),
                        dim("num_key_value_heads", 256)?.unwrap_or(8),
                        dim("head_dim", 4096)?.unwrap_or(128),
                    ))
                } else {
                    None
                }
            },
            config_sha256: hash,
            dflash2: ["kind", "role", "architecture", "model_type"]
                .iter()
                .any(|k| meta[k] == "dflash2"),
            ..Self::default()
        })
    }
    fn classify(&mut self, group: &str, bytes: u64) -> io::Result<()> {
        let counter = match group {
            "expert" | "experts" | "routed_experts" => &mut self.experts_bytes,
            "vision" | "vision_tower" => &mut self.vision_bytes,
            "table" | "tables" | "ple" | "ngram" => &mut self.ple_bytes,
            "mtp" => &mut self.mtp_bytes,
            _ => return Ok(()), // Unknown groups are always resident.
        };
        *counter = counter
            .checked_add(bytes)
            .ok_or_else(|| io::Error::other("FITQ size overflow"))?;
        Ok(())
    }
}

/// Locate a FITQ candidate without mapping weights. Never treat a manifest as MLX,
/// even when validation will fail. `inspect` is required before admission.
pub fn locate(path: &Path) -> io::Result<Option<PathBuf>> {
    if path.is_dir() {
        if path.join(MANIFEST).try_exists()? {
            return Ok(Some(path.to_owned()));
        }
        if path.join("model.safetensors").exists()
            || path.join("model.safetensors.index.json").exists()
        {
            return Ok(None);
        }
        let mut candidate = None;
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            if entry.path().extension().is_some_and(|e| e == "fitq")
                && entry.file_type()?.is_file()
                && candidate.replace(entry.path()).is_some()
            {
                return Err(io::Error::other("multiple FITQ files: specify a file"));
            }
        }
        return Ok(candidate);
    }
    if !path.is_file() {
        return Ok(None);
    }
    if !path.extension().is_some_and(|e| e == "fitq") {
        let mut magic = [0; 4];
        if fs::File::open(path)?.read(&mut magic)? != 4 || &magic != b"FITQ" {
            return Ok(None);
        }
    }
    Ok(Some(path.to_owned()))
}

pub fn inspect(path: &Path) -> io::Result<Option<Checkpoint>> {
    let Some(path) = locate(path)? else {
        return Ok(None);
    };
    if path.is_dir() {
        let f = Folder::open(&path)?;
        let meta = &f.manifest()["meta"];
        let mut model = Checkpoint::new(meta, "fitq2")?;
        // Some published manifests nest identity alongside the model config.
        if model.architecture == "unknown" && meta["model"]["model_type"].is_string() {
            let nested = Checkpoint::new(&meta["model"], "fitq2")?;
            if nested.config_sha256.is_none() {
                return Err(io::Error::other("invalid FITQ model identity"));
            }
            model.dflash2 |= nested.dflash2;
            model.architecture = nested.architecture;
            model.attention_shape = nested.attention_shape;
            model.config_sha256 = nested.config_sha256;
        }
        if model.config_sha256.is_none() && meta["model"]["config_sha256"].is_string() {
            model.config_sha256 = Checkpoint::new(&meta["model"], "fitq2")?.config_sha256;
        }
        model.a8_block_size = f.a8_block_size();
        for record in meta["shards"].as_array().unwrap() {
            let s: DownloadShard = serde_json::from_value(record.clone())?;
            let file = fs::symlink_metadata(path.join(&s.file))?;
            if !file.is_file() || file.len() != s.bytes {
                return Err(io::Error::other("FITQ shard size mismatch"));
            }
            model.disk_bytes = model
                .disk_bytes
                .checked_add(s.bytes)
                .ok_or_else(|| io::Error::other("FITQ size overflow"))?;
            model.classify(&s.group, s.bytes)?;
        }
        // Converted heads may share the core shard. Count tensor data only,
        // and keep the full shard resident in MiniCPM5 and Nano admission.
        let family = model.native_family();
        if model.mtp_bytes == 0 && family.is_some() {
            for name in f.manifest()["tensors"].as_object().unwrap().keys() {
                let head = match family {
                    Some(NativeFamily::Qwen) => {
                        name.starts_with("mtp.") || name.starts_with("L40.in.mtp.")
                    }
                    Some(NativeFamily::Mini) => name == "mtp.proj.weight",
                    Some(NativeFamily::Nano) => name.starts_with("mtp_") || name.contains(".mtp_"),
                    _ => false,
                };
                if head {
                    let bytes = f.tensor_bytes(name)? as u64;
                    // Older Qwen packs put the head's experts in the streamed
                    // group. Never credit the same bytes twice with MTP off.
                    if family == Some(NativeFamily::Qwen) {
                        let shard = f
                            .shard_for(name)
                            .ok_or_else(|| io::Error::other("missing FITQ shard"))?;
                        if matches!(
                            meta["shards"][shard]["group"].as_str(),
                            Some("expert" | "experts" | "routed_experts")
                        ) {
                            model.experts_bytes = model
                                .experts_bytes
                                .checked_sub(bytes)
                                .ok_or_else(|| io::Error::other("invalid FITQ expert size"))?;
                        }
                    }
                    model.classify("mtp", bytes)?;
                }
            }
        }
        return Ok(Some(model));
    }
    let container = Container::open(&path)?;
    let mut model = Checkpoint::new(&container.header()["meta"], "fitq1")?;
    model.disk_bytes = fs::metadata(path)?.len();
    // Leave the header and alignment gaps resident; credit only validated payloads.
    for tensor in container.header()["tensors"].as_object().unwrap().values() {
        for part in tensor["parts"].as_object().unwrap().values() {
            model.classify(
                tensor["role"].as_str().unwrap_or_default(),
                part[1].as_u64().unwrap(),
            )?;
        }
    }
    Ok(Some(model))
}

#[test]
fn table_accounting_and_shard_names() {
    let mut target =
        Checkpoint::new(&serde_json::json!({"architecture":"qwen4_moe"}), "fitq2").unwrap();
    for group in ["table", "tables", "ple", "ngram"] {
        target.classify(group, 5 << 30).unwrap();
    }
    assert_eq!(target.ple_bytes, 20 << 30);
    for file in [
        ".safetensors",
        "..safetensors",
        "-bad.safetensors",
        "core.safetensors",
    ] {
        let data = serde_json::json!({"meta":{"shards":[{"file":file,"bytes":1,"sha256":"0".repeat(64)}]}});
        assert_eq!(
            download_shards(data.to_string().as_bytes()).is_ok(),
            file == "core.safetensors"
        );
    }
}
