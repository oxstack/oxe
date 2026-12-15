use crate::download::Weight;
use serde::Deserialize;

#[derive(Deserialize)]
struct Entry {
    path: String,
    size: Option<u64>,
    lfs: Option<Lfs>,
}
#[derive(Deserialize)]
struct Lfs {
    oid: String,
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

fn select(mut entries: Vec<Entry>, filter: Option<&str>) -> Result<Vec<Entry>, String> {
    entries.retain(|e| e.path.ends_with(".gguf") && e.path.split('/').all(component));
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    let choices = ["Q4_K_M", "Q4_K_S", "Q6_K"];
    let filters = filter
        .as_ref()
        .map_or(choices.as_slice(), std::slice::from_ref);
    let chosen = filters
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
        .ok_or("no matching GGUF, specify hf:owner/repo:filename.gguf")?;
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
    Ok(entries)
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
    let tree = format!("{base}/api/models/{repo}/tree/main");
    let mut url = format!("{tree}?recursive=true");
    let mut entries = Vec::new();
    let mut budget = 16_u64 << 20;
    loop {
        let mut response = agent.get(&url).call().map_err(|e| e.to_string())?;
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
    let files = select(entries, filter)?
        .into_iter()
        .map(|entry| Weight {
            url: format!("{base}/{repo}/resolve/main/{}", entry.path),
            size: entry.size,
            sha: entry.lfs.map(|l| l.oid),
        })
        .collect();
    Ok((format!("{owner}--{name}"), files))
}
