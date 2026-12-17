use image_spec::Inventory;
use serde_json::Value;
use std::{
    cell::Cell,
    io::{self, Cursor, Error, Read},
    path::Path,
    time::Duration,
};

const LIMIT: usize = 8 << 20;
const JSON_LIMIT: usize = 1 << 20;

/// Return at most count bytes and the complete object length.
/// Metadata endpoints may return a bounded 200 response. Weights require 206.
pub trait RemoteReader {
    fn read(
        &self,
        url: &str,
        start: u64,
        count: usize,
        metadata: bool,
    ) -> io::Result<(Vec<u8>, u64)>;
}
pub struct Http;
impl RemoteReader for Http {
    fn read(
        &self,
        url: &str,
        start: u64,
        count: usize,
        metadata: bool,
    ) -> io::Result<(Vec<u8>, u64)> {
        if count == 0 || count > LIMIT {
            return Err(Error::other("invalid range size"));
        }
        let end = start
            .checked_add(count as u64)
            .and_then(|n| n.checked_sub(1))
            .ok_or_else(|| Error::other("invalid range"))?;
        let mut response = ureq::get(url)
            .config()
            .timeout_global(Some(Duration::from_secs(20)))
            .build()
            .header("Accept-Encoding", "identity")
            .header("Range", format!("bytes={start}-{end}"))
            .call()
            .map_err(|e| {
                Error::other(format!(
                    "Hugging Face request failed ({e}). For gated models inspect a local copy."
                ))
            })?;
        let total = match response.status().as_u16() {
            206 => {
                let range = response
                    .headers()
                    .get("Content-Range")
                    .and_then(|h| h.to_str().ok())
                    .and_then(|h| h.strip_prefix("bytes "))
                    .and_then(|h| h.split_once('/'))
                    .ok_or_else(|| Error::other("missing Content-Range"))?;
                let total = range.1.parse::<u64>().map_err(Error::other)?;
                if total <= start || range.0 != format!("{}-{}", start, end.min(total - 1)) {
                    return Err(Error::other("unexpected range"));
                }
                Some(total)
            }
            200 if metadata && start == 0 => None,
            _ => {
                return Err(Error::other(
                    "server refused range, stopping before reading weights",
                ))
            }
        };
        let mut buf = Vec::new();
        response
            .body_mut()
            .as_reader()
            .take(count as u64 + u64::from(total.is_none()))
            .read_to_end(&mut buf)?;
        if buf.len() > count {
            return Err(Error::other("response over budget"));
        }
        let len = buf.len() as u64;
        Ok((buf, total.unwrap_or(len)))
    }
}

struct Session<'a> {
    reader: &'a dyn RemoteReader,
    left: Cell<usize>,
    calls: Cell<usize>,
}
impl Session<'_> {
    fn get(&self, url: &str, start: u64, n: usize, json: bool) -> io::Result<(Vec<u8>, u64)> {
        let n = if json { n.min(self.left.get()) } else { n };
        if n == 0 || n > self.left.get() || self.calls.get() >= 128 {
            return Err(Error::other("inspection budget exceeded"));
        }
        self.calls.set(self.calls.get() + 1);
        let (data, total) = self.reader.read(url, start, n, json)?;
        let remaining = total
            .checked_sub(start)
            .ok_or_else(|| Error::other("invalid object length"))?;
        if data.len() as u64 != remaining.min(n as u64) || (json && remaining > n as u64) {
            return Err(Error::other("short or oversized response"));
        }
        self.left.set(self.left.get() - data.len());
        Ok((data, total))
    }
    fn json(&self, url: &str) -> io::Result<Value> {
        let value: Value = serde_json::from_slice(&self.get(url, 0, JSON_LIMIT, true)?.0)?;
        if !value.is_object() {
            return Err(Error::other("expected JSON object"));
        }
        Ok(value)
    }
}
struct Stream<'a> {
    session: &'a Session<'a>,
    url: String,
    offset: u64,
    total: u64,
}
impl Read for Stream<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.offset == self.total || out.is_empty() {
            return Ok(0);
        }
        let (data, total) = self.session.get(&self.url, self.offset, out.len(), false)?;
        if self.total != total {
            return Err(Error::other("object changed"));
        }
        out[..data.len()].copy_from_slice(&data);
        self.offset += data.len() as u64;
        Ok(data.len())
    }
}
fn valid(path: &str) -> bool {
    path.split('/').all(|part| {
        !matches!(part, "" | "." | "..")
            && part
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
    })
}

pub(crate) fn inventory(input: &str, reader: &dyn RemoteReader) -> io::Result<Inventory> {
    let input = input
        .strip_prefix("https://huggingface.co/")
        .unwrap_or(input)
        .trim_end_matches('/');
    let parts: Vec<_> = input.split('/').collect();
    if !valid(input) || parts.len() < 2 {
        return Err(Error::other(
            "expected local path or Hugging Face owner/repo",
        ));
    }
    let repo = parts[..2].join("/");
    let session = Session {
        reader,
        left: Cell::new(LIMIT),
        calls: Cell::new(0),
    };
    let mut inv = Inventory::default();
    let mut rev = "main".to_string();
    let file = match &parts[2..] {
        [] | ["tree", "main"] => {
            let listing = session.json(&format!("https://huggingface.co/api/models/{repo}"))?;
            if let Some(sha) = listing["sha"]
                .as_str()
                .filter(|s| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            {
                rev = sha.into()
            }
            let names: Vec<_> = listing["siblings"]
                .as_array()
                .ok_or_else(|| Error::other("missing repository listing"))?
                .iter()
                .filter_map(|x| x["rfilename"].as_str())
                .collect();
            let dir = if names.iter().any(|s| s.starts_with("transformer/")) {
                "transformer/"
            } else {
                ""
            };
            let config = format!("{dir}config.json");
            for (name, target) in [
                ("model_index.json", &mut inv.model_index),
                (config.as_str(), &mut inv.config),
            ] {
                if names.contains(&name) {
                    *target = session.json(&format!(
                        "https://huggingface.co/{repo}/resolve/{rev}/{name}"
                    ))?
                }
            }
            let mut choices: Vec<_> = names
                .into_iter()
                .filter(|s| {
                    s.strip_prefix(dir).is_some_and(|f| !f.contains('/'))
                        && (s.ends_with(".safetensors.index.json")
                            || s.ends_with(".gguf")
                            || s.ends_with(".safetensors"))
                })
                .collect();
            if choices.iter().any(|s| s.ends_with(".index.json")) {
                choices.retain(|s| s.ends_with(".index.json"))
            }
            if choices.len() != 1 {
                return Err(Error::other(
                    "expected one transformer, give a specific HF file URL or shard index",
                ));
            }
            choices[0].to_owned()
        }
        ["resolve" | "blob", revision, rest @ ..] if !rest.is_empty() => {
            rev = revision.to_string();
            rest.join("/")
        }
        _ => return Err(Error::other("unsupported Hugging Face URL")),
    };
    inv.read_from(
        Path::new(&file),
        |p| -> io::Result<(Box<dyn Read + '_>, u64)> {
            let name = p
                .to_str()
                .filter(|s| valid(s))
                .ok_or_else(|| Error::other("invalid remote filename"))?;
            let url = format!("https://huggingface.co/{repo}/resolve/{rev}/{name}");
            if name.ends_with(".json") {
                let (data, len) = session.get(&url, 0, JSON_LIMIT, true)?;
                return Ok((Box::new(Cursor::new(data)), len));
            }
            let (prefix, total) = session.get(&url, 0, 8, false)?;
            let rest = Stream {
                session: &session,
                url,
                offset: prefix.len() as u64,
                total,
            };
            Ok((Box::new(Cursor::new(prefix).chain(rest)), total))
        },
    )
    .map_err(Error::other)?;
    Ok(inv)
}
