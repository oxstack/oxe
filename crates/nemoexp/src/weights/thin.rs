//! Portable dense checkpoint for sessions that always use packed experts.
use super::*;
use serde::{Deserialize, Serialize};
use std::{fs, io::Write};

const MANIFEST: &str = "thin_manifest.json";
const DENSE: &str = "dense.safetensors";
const METADATA: &[&str] = &[
    "params.json",
    "tekken.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "tokenizer.model.v3",
    "vocab.json",
    "merges.txt",
];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    checkpoint_fingerprint: String,
    bundle_blake3: String,
}

fn io(e: std::io::Error) -> String {
    e.to_string()
}

pub(super) fn present(path: &Path) -> Result<bool> {
    path.join(MANIFEST).try_exists().map_err(io)
}

pub(super) fn routed(key: &str) -> bool {
    key.split('.').any(|part| part == "experts")
}

// The original fingerprint includes file locations and mtimes. Bind it to
// portable metadata and the dense header + payload without recording paths.
fn metadata(
    path: &Path,
    dest: Option<&Path>,
    fingerprint: &[u8; 32],
) -> Result<(Descriptor, blake3::Hasher)> {
    let mut hash = blake3::Hasher::new();
    hash.update(b"Nano thin v1");
    hash.update(fingerprint);
    let mut desc = None;
    for &name in METADATA {
        let src = path.join(name);
        if !matches!(name, "params.json" | "tekken.json") && !src.try_exists().map_err(io)? {
            continue;
        }
        let bytes = json(
            &src,
            if name == "params.json" {
                1 << 20
            } else {
                128 << 20
            },
        )?;
        if name == "params.json" {
            desc = Some(Descriptor::from_params(&bytes)?);
        }
        hash.update(name.as_bytes());
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(&bytes);
        if let Some(out) = dest {
            fs::write(out.join(name), bytes).map_err(io)?;
        }
    }
    Ok((desc.ok_or("missing params.json")?, hash))
}

impl Files {
    pub(crate) fn open_dense_only(path: &Path) -> Result<(Self, Descriptor)> {
        if !path.is_dir() || !present(path)? {
            return Self::open(path);
        }
        let manifest: Manifest = serde_json::from_slice(&json(&path.join(MANIFEST), 4096)?)
            .map_err(|e| e.to_string())?;
        if manifest.version != 1 {
            return Err("unsupported thin bundle version".into());
        }
        let fingerprint = *blake3::Hash::from_hex(&manifest.checkpoint_fingerprint)
            .map_err(|_| "invalid thin checkpoint fingerprint")?
            .as_bytes();
        let (desc, mut hash) = metadata(path, None, &fingerprint)?;
        let src = Source::open(&path.join(DENSE))?;
        let mut map = HashMap::new();
        read_shard(&src, &mut hash, None, &mut map)?;
        std::io::copy(&mut &src.file, &mut hash).map_err(io)?;
        if hash.finalize().to_hex().as_str() != manifest.bundle_blake3 {
            return Err("thin bundle checksum or checkpoint fingerprint mismatch".into());
        }
        Ok((
            Self {
                mtp_q4: std::env::var("OXE_NEMO_MTP_Q4").as_deref() == Ok("1"),
                latin: None,
                fingerprint,
                st: true,
                thin: true,
                map,
            },
            desc,
        ))
    }
}

/// Export the dense companion for a pack made from this exact checkpoint.
/// The caller supplies the existing pack separately to Engine::open_stq.
pub fn write_thin_bundle(checkpoint: &Path, output: &Path) -> Result<()> {
    export(checkpoint, output, NANO)
}

pub(crate) fn export(checkpoint: &Path, output: &Path, shape: Shape) -> Result<()> {
    if !checkpoint.is_dir() {
        return Err("expected a Mistral safetensors directory".into());
    }
    if output.try_exists().map_err(io)? {
        return Err("thin bundle destination already exists".into());
    }
    let (files, desc) = Files::open(checkpoint)?;
    files.build_plan(&desc, shape, false, DenseQuantMode::Q8, None, None)?;
    let tmp = tempfile::tempdir_in(output.parent().unwrap_or(Path::new("."))).map_err(io)?;
    let (_, mut hash) = metadata(checkpoint, Some(tmp.path()), &files.fingerprint)?;
    let mut tensors: Vec<_> = files.map.iter().filter(|(key, _)| !routed(key)).collect();
    tensors.sort_unstable_by_key(|(key, _)| *key);
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for &(key, t) in &tensors {
        let end = offset
            .checked_add(t.span.len)
            .ok_or("dense payload too large")?;
        header.insert(
            key.clone(),
            serde_json::json!({"dtype":t.dtype,"shape":t.shape,"data_offsets":[offset,end]}),
        );
        offset = end;
    }
    let mut header = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    if header.len() > 8 << 20 {
        return Err("oversize dense header".into());
    }
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut out = File::create_new(tmp.path().join(DENSE)).map_err(io)?;
    let len = (header.len() as u64).to_le_bytes();
    out.write_all(&len).map_err(io)?;
    hash.update(&len);
    out.write_all(&header).map_err(io)?;
    hash.update(&header);
    const CHUNK: usize = 1 << 20;
    for (_, t) in tensors {
        for start in (0..t.span.len).step_by(CHUNK) {
            let bytes = t
                .span
                .part(start, CHUNK.min(t.span.len - start))
                .read(false)?;
            out.write_all(&bytes).map_err(io)?;
            hash.update(&bytes);
        }
    }
    out.sync_all().map_err(io)?;
    let manifest = Manifest {
        version: 1,
        checkpoint_fingerprint: blake3::Hash::from(files.fingerprint).to_hex().to_string(),
        bundle_blake3: hash.finalize().to_hex().to_string(),
    };
    fs::write(
        tmp.path().join(MANIFEST),
        serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(io)?;
    fs::rename(tmp.path(), output).map_err(io)
}
