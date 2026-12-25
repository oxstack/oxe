// SPDX-License-Identifier: MIT
//! Read-only GGUF overlays. Keep the source and sidecar immutable while attached.
use fitq::container_v2::Folder;
use sha2::{Digest, Sha256};
use std::{
    io::{self, Error, ErrorKind},
    path::Path,
    sync::Arc,
};

pub fn discover(model: &Path, mode: &str) -> io::Result<Option<Arc<Folder>>> {
    let invalid = || {
        Error::new(
            ErrorKind::InvalidData,
            "invalid FITQ2 sidecar or source identity",
        )
    };
    let normalized = mode.trim().to_ascii_lowercase();
    let mode = normalized.as_str();
    match mode {
        "off" => return Ok(None),
        "auto" | "on" => {}
        _ => return Err(invalid()),
    }
    // A native FITQ checkpoint is already a directory. Its Metal head
    // consumes the same switch and has no GGUF sidecar to attach.
    if model.is_dir() {
        return Ok(None);
    }
    let dir = model.with_extension("fitq2");
    match dir.symlink_metadata() {
        Err(e) if mode == "auto" && e.kind() == ErrorKind::NotFound => return Ok(None),
        Ok(m) if m.is_dir() => {}
        _ => return Err(invalid()),
    }
    let mut hash = Sha256::new();
    io::copy(
        &mut io::BufReader::new(std::fs::File::open(model)?),
        &mut hash,
    )?;
    let digest = format!("{:x}", hash.finalize());
    let folder = Folder::open_with_options(dir, Default::default())?;
    let meta = &folder.manifest()["meta"];
    if meta["source_sha256"] != digest
        || folder.a8_block_size() != Some(128)
        || folder
            .shard_for("fitq_source")
            .and_then(|i| folder.mapped(i))
            .and_then(|s| s.part("fitq_source", "data"))
            != Some(digest.as_bytes())
    {
        return Err(invalid());
    }
    let gate = meta["sqnr_gate_db"].as_f64().ok_or_else(invalid)?;
    let quality = meta["quality"].as_object().ok_or_else(invalid)?;
    for (name, row) in quality {
        match row["source"].as_str() {
            Some("gguf") if folder.plan(name).is_none() => {}
            Some("fq3p5")
                if row["sqnr_db"].as_f64().is_some_and(|v| v >= gate)
                    && row["kl"].as_f64().is_some_and(|v| v >= 0.)
                    && folder
                        .plan(name)
                        .is_some_and(|p| p.code == fitq::code::CodeId::Fq3p5) => {}
            _ => return Err(invalid()),
        }
    }
    for name in folder.manifest()["tensors"]
        .as_object()
        .ok_or_else(invalid)?
        .keys()
    {
        if folder.plan(name).is_some() && !quality.contains_key(name) {
            return Err(invalid());
        }
    }
    Ok(Some(Arc::new(folder)))
}

#[test]
fn native_directory_has_no_gguf_overlay() {
    assert!(discover(Path::new("."), "on").unwrap().is_none());
    assert!(discover(Path::new("."), "invalid").is_err());
}
