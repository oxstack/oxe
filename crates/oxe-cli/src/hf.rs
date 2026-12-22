use crate::download::Weight;
use oxe_control::checkpoint::{download_shards, MANIFEST};
use serde::Deserialize;
use sha2::{Digest, Sha256};

#[derive(Deserialize)]
struct Entry {
    #[serde(alias = "rfilename")]
    path: String,
    size: Option<u64>,
    lfs: Option<Lfs>,
}
#[derive(Deserialize)]
struct Lfs {
    #[serde(alias = "sha256")]
    oid: String,
    size: Option<u64>,
}

fn component(s: &str) -> bool {
    !s.is_empty()
        && !matches!(s, "." | "..")
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

fn shard(path: &str) -> Option<(&str, usize, usize)> {
    let (left, total) = path.strip_suffix(".gguf")?.rsplit_once("-of-")?;
    let (stem, index) = left.rsplit_once('-')?;
    if index.len() != 5 || total.len() != 5 {
        return None;
    }
    Some((stem, index.parse().ok()?, total.parse().ok()?))
}

fn select(mut entries: Vec<Entry>, filter: Option<&str>) -> Result<Option<Vec<Entry>>, String> {
    entries.retain(|e| e.path.ends_with(".gguf") && e.path.split('/').all(component));
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    let choices = ["Q4_K_M", "Q4_K_S", "Q6_K"];
    let filters = filter
        .as_ref()
        .map_or(choices.as_slice(), std::slice::from_ref);
    let Some(chosen) = filters
        .iter()
        .find_map(|q| {
            entries
                .iter()
                .find(|e| e.path == *q || e.path.rsplit('/').next() == Some(*q))
                .or_else(|| {
                    entries.iter().find(|e| {
                        let name = e.path.rsplit('/').next().unwrap().to_ascii_uppercase();
                        !name.starts_with("MMPROJ") && name.contains(&q.to_ascii_uppercase())
                    })
                })
        })
        .or_else(|| {
            if filter.is_none() && entries.len() == 1 {
                entries.first()
            } else {
                None
            }
        })
    else {
        return Ok(None);
    };
    let path = chosen.path.clone();
    if let Some((stem, _, total)) = shard(&path) {
        entries.retain(|e| shard(&e.path).is_some_and(|(s, _, n)| s == stem && n == total));
        if total == 0
            || entries.len() != total
            || entries
                .iter()
                .enumerate()
                .any(|(i, e)| shard(&e.path).unwrap().1 != i + 1)
        {
            return Err(format!("incomplete shard set for {stem}"));
        }
    } else {
        entries.retain(|e| e.path == path);
        if entries.len() != 1 {
            return Err("duplicate GGUF".into());
        }
    }
    Ok(Some(entries))
}

pub fn resolve(
    agent: &ureq::Agent,
    base: &str,
    spec: &str,
) -> Result<(String, Vec<Weight>), String> {
    let (repo, filter) = spec
        .split_once(':')
        .map_or((spec, None), |(r, q)| (r, Some(q)));
    let (owner, name) = repo
        .split_once('/')
        .ok_or("expected hf:owner/repo[:quant or filename]")?;
    if !component(owner) || !component(name) || filter == Some("") {
        return Err("invalid Hugging Face spec".into());
    }
    let id = format!("{owner}--{name}");
    if matches!(
        filter,
        Some("mlx" | "safetensors" | "model.safetensors" | "model.safetensors.index.json")
    ) {
        return checkpoint(agent, base, repo, None).map(|files| (id, files));
    }
    if let Some(kind) = filter.filter(|f| matches!(*f, "fitq1" | "fitq2") || f.ends_with(".fitq")) {
        return checkpoint(agent, base, repo, Some(kind)).map(|files| (id, files));
    }
    let tree = format!("{base}/api/models/{repo}/tree/main");
    let mut url = format!("{tree}?recursive=true");
    let mut entries = Vec::new();
    let mut budget = 16_u64 << 20;
    loop {
        let mut response = crate::download::get(agent, &url, 0).map_err(|e| e.to_string())?;
        if !response.status().is_success() {
            return Err(format!("{repo}: HTTP {}", response.status()));
        }
        let bytes = response
            .body_mut()
            .with_config()
            .limit(budget)
            .read_to_vec()
            .map_err(|e| e.to_string())?;
        budget = budget.saturating_sub(bytes.len() as u64);
        let page: Vec<Entry> = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        entries.extend(page);
        let next = response
            .headers()
            .get("link")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.split(',').find(|p| p.contains("rel=\"next\"")))
            .and_then(|p| p.trim().strip_prefix('<')?.split_once('>'));
        let Some((link, _)) = next else { break };
        if budget == 0
            || entries.len() > 10000
            || !link.starts_with(&format!("{tree}?"))
            || link == url
        {
            return Err("invalid or oversized repository listing".into());
        }
        url = link.to_owned();
    }
    if filter.is_none() && !entries.iter().any(|e| e.path.ends_with(".gguf")) {
        let names: Vec<_> = entries.iter().map(|e| e.path.as_str()).collect();
        if names.contains(&MANIFEST) || names.iter().any(|s| component(s) && s.ends_with(".fitq")) {
            let kind = if names.contains(&MANIFEST) {
                "fitq2"
            } else {
                "fitq1"
            };
            return checkpoint(agent, base, repo, Some(kind)).map(|files| (id, files));
        }
    }
    let candidate = filter.is_none()
        && entries
            .iter()
            .any(|e| matches!(e.path.as_str(), "model.safetensors" | INDEX));
    let Some(selected) = select(entries, filter)? else {
        if candidate {
            return checkpoint(agent, base, repo, None).map(|files| (id, files));
        }
        return Err("no matching GGUF, specify hf:owner/repo:filename.gguf".into());
    };
    let files = selected
        .into_iter()
        .map(|entry| Weight {
            url: format!("{base}/{repo}/resolve/main/{}", entry.path),
            size: entry.size,
            sha: entry.lfs.map(|l| l.oid),
        })
        .collect();
    Ok((id, files))
}

const INDEX: &str = "model.safetensors.index.json";

#[derive(Deserialize)]
struct Repository {
    sha: String,
    siblings: Vec<Entry>,
}

fn metadata(agent: &ureq::Agent, url: &str) -> Result<Vec<u8>, String> {
    let limit = if url.ends_with("/tokenizer.json") || url.ends_with(MANIFEST) {
        64 << 20
    } else {
        16 << 20
    };
    let mut response = crate::download::get(agent, url, 0).map_err(|e| e.to_string())?;
    if !response.status().is_success() {
        return Err(format!("{url}: HTTP {}", response.status()));
    }
    response
        .body_mut()
        .with_config()
        .limit(limit)
        .read_to_vec()
        .map_err(|e| e.to_string())
}

fn shards(bytes: &[u8]) -> Result<std::collections::BTreeSet<String>, String> {
    #[derive(Deserialize)]
    struct Index {
        weight_map: std::collections::HashMap<String, String>,
    }
    let index: Index = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    let names: std::collections::BTreeSet<_> = index.weight_map.into_values().collect();
    if names.is_empty()
        || names.len() > 1024
        || names
            .iter()
            .any(|n| !component(n) || !n.ends_with(".safetensors"))
    {
        return Err("invalid checkpoint shard set".into());
    }
    Ok(names)
}

// Pin the manifest and every resolve URL to the same commit, even if main
// advances while a large checkpoint is downloading.
fn checkpoint(
    agent: &ureq::Agent,
    base: &str,
    repo: &str,
    fitq: Option<&str>,
) -> Result<Vec<Weight>, String> {
    let manifest: Repository = serde_json::from_slice(&metadata(
        agent,
        &format!("{base}/api/models/{repo}?blobs=true"),
    )?)
    .map_err(|e| e.to_string())?;
    let rev = manifest.sha;
    if rev.len() != 40 || !rev.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("invalid Hub revision".into());
    }
    let mut files = std::collections::HashMap::new();
    for e in manifest.siblings {
        if !component(&e.path) {
            continue;
        }
        let w = Weight {
            url: format!("{base}/{repo}/resolve/{rev}/{}", e.path),
            size: e.size.or_else(|| e.lfs.as_ref()?.size),
            sha: e.lfs.map(|l| l.oid),
        };
        if files.insert(e.path, w).is_some() {
            return Err("duplicate Hub file".into());
        }
    }
    let mut plan = vec![];
    if let Some(kind) = fitq.filter(|k| *k != "fitq2") {
        let name = if kind == "fitq1" {
            let mut choices = files.keys().filter(|k| k.ends_with(".fitq"));
            let name = choices.next().ok_or("missing .fitq file")?;
            if choices.next().is_some() {
                return Err("multiple FITQ files: specify :filename.fitq".into());
            }
            name.clone()
        } else {
            kind.to_owned()
        };
        let mut container = files.remove(&name).ok_or("missing FITQ file")?;
        // Non-LFS files carry no Hub SHA-256. Pin small blobs explicitly so
        // a cached, same-size container from an older revision cannot win.
        if container.sha.is_none() {
            let bytes = metadata(agent, &container.url)?;
            container.sha = Some(format!("{:x}", Sha256::digest(bytes)));
        }
        plan.push(container);
        for name in [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "generation_config.json",
        ] {
            if let Some(w) = files.remove(name) {
                plan.push(w);
            }
        }
        return Ok(plan);
    }
    for name in ["config.json", "tokenizer.json"] {
        if let Some(file) = files.remove(name) {
            plan.push(file);
        } else if fitq.is_none() {
            return Err(format!("missing {name}"));
        }
    }
    for name in [
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
    ] {
        if let Some(w) = files.remove(name) {
            plan.push(w)
        }
    }
    if fitq == Some("fitq2") {
        let mut manifest = files.remove(MANIFEST).ok_or("missing FITQ manifest")?;
        let data = metadata(agent, &manifest.url)?;
        let hash = format!("{:x}", Sha256::digest(&data));
        if manifest.sha.as_ref().is_some_and(|v| v != &hash)
            || manifest.size.is_some_and(|n| n != data.len() as u64)
        {
            return Err("FITQ manifest mismatch".into());
        }
        manifest.sha = Some(hash);
        plan.push(manifest);
        for shard in download_shards(&data).map_err(|e| e.to_string())? {
            let mut w = files
                .remove(&shard.file)
                .ok_or_else(|| format!("missing FITQ shard {}", shard.file))?;
            if w.size.is_some_and(|n| n != shard.bytes)
                || w.sha.as_ref().is_some_and(|h| h != &shard.sha256)
            {
                return Err(format!("FITQ size or SHA-256 mismatch: {}", shard.file));
            }
            w.sha = Some(shard.sha256);
            w.size = Some(shard.bytes);
            plan.push(w);
        }
        for (name, w) in files {
            if matches!(
                name.as_str(),
                INDEX
                    | "cuteafd.json"
                    | "special_tokens_map.json"
                    | "tokenizer.model"
                    | "tiktoken.model"
                    | "added_tokens.json"
                    | "vocab.json"
                    | "merges.txt"
            ) || (name.starts_with("reply-ref-") && name.ends_with(".safetensors"))
            {
                plan.push(w);
            }
        }
        return Ok(plan);
    }
    if files.contains_key(MANIFEST) {
        return Err("FITQ checkpoint: select :fitq2".into());
    }
    if let Some(mut index) = files.remove(INDEX) {
        let bytes = metadata(agent, &index.url)?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        if index.sha.as_ref().is_some_and(|s| s != &digest)
            || index.size.is_some_and(|n| n != bytes.len() as u64)
        {
            return Err("checkpoint index mismatch".into());
        }
        index.sha = Some(digest);
        plan.push(index);
        for name in shards(&bytes)? {
            plan.push(
                files
                    .remove(&name)
                    .ok_or_else(|| format!("missing shard {name}"))?,
            );
        }
    } else {
        plan.push(
            files
                .remove("model.safetensors")
                .ok_or("missing model.safetensors")?,
        );
    }
    Ok(plan)
}

/// An older revision may leave an index or template that takes precedence
/// over the new files. Fail before touching the directory in that case.
/// Non-LFS metadata has no Hub SHA-256. On resume compare it with the
/// pinned content, since an equal byte count does not imply the same config.
pub fn prepare_checkpoint(
    agent: &ureq::Agent,
    dir: &std::path::Path,
    files: &mut [Weight],
) -> Result<(), String> {
    for name in [
        INDEX,
        MANIFEST,
        "cuteafd.json",
        "tiktoken.model",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
    ] {
        if !files.iter().any(|w| w.name() == name)
            && dir.join(name).try_exists().map_err(|e| e.to_string())?
        {
            return Err(format!(
                "stale {name} in {}, move the checkpoint aside",
                dir.display()
            ));
        }
    }
    for file in files {
        if file.sha.is_some()
            || file.name().ends_with(".safetensors")
            || file.name().ends_with(".fitq")
        {
            continue;
        }
        let path = dir.join(file.name());
        if path.exists() || path.with_added_extension("part").exists() {
            let data = metadata(agent, &file.url)?;
            file.sha = Some(format!("{:x}", Sha256::digest(data)));
        }
    }
    Ok(())
}

#[test]
fn index_requires_safe_unique_shards() {
    for name in ["../x.safetensors", "a/b.safetensors", "model.gguf", ""] {
        assert!(shards(format!(r#"{{"weight_map":{{"x":"{name}"}}}}"#).as_bytes()).is_err());
    }
    assert_eq!(
        shards(br#"{"weight_map":{"x":"a.safetensors","y":"a.safetensors"}}"#)
            .unwrap()
            .len(),
        1
    );
}
