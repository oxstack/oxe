//! Stream one checkpoint file at a time. A final filename always denotes a complete file.
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

/// A dual-stack Hub can return an unreachable IPv6 address first. Retry
/// connect timeouts over IPv4 with the same TLS policy and Range header.
pub fn get(
    agent: &ureq::Agent,
    url: &str,
    offset: u64,
) -> Result<ureq::http::Response<ureq::Body>, ureq::Error> {
    let request = || {
        let req = agent.get(url);
        if offset == 0 {
            req
        } else {
            req.header("Range", format!("bytes={offset}-"))
        }
    };
    match request().call() {
        Err(ureq::Error::Timeout(ureq::Timeout::Connect)) => request()
            .config()
            .ip_family(ureq::config::IpFamily::Ipv4Only)
            .build()
            .call(),
        other => other,
    }
}

pub struct Weight {
    pub url: String,
    pub sha: Option<String>,
    pub size: Option<u64>,
}

impl Weight {
    pub fn name(&self) -> &str {
        self.url.rsplit('/').next().unwrap()
    }

    fn valid(&self, hash: Sha256, bytes: u64) -> bool {
        bytes > 0
            && self.size.is_none_or(|n| n == bytes)
            && self
                .sha
                .as_ref()
                .is_none_or(|s| *s == format!("{:x}", hash.finalize()))
    }

    pub fn fetch(
        &self,
        agent: &ureq::Agent,
        dir: &Path,
        index: usize,
        total: usize,
    ) -> io::Result<PathBuf> {
        eprintln!("File {index}/{total} · {}", self.name());
        let dest = dir.join(self.name());
        let part = dest.with_added_extension("part");
        for path in [&dest, &part] {
            match path.symlink_metadata() {
                Ok(m) if !m.is_file() => {
                    return Err(io::Error::other(format!(
                        "expected regular file: {}",
                        path.display()
                    )))
                }
                Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
                _ => {}
            }
        }
        if dest.exists() {
            eprintln!("Checking {}", self.name());
            let mut hash = Sha256::new();
            let count = io::copy(&mut File::open(&dest)?, &mut hash)?;
            if self.valid(hash, count) {
                return Ok(dest);
            }
            return Err(io::Error::other(format!(
                "size or SHA-256 mismatch, move aside {}",
                dest.display()
            )));
        }
        let mut file = File::options()
            .read(true)
            .append(true)
            .create(true)
            .open(&part)?;
        file.try_lock().map_err(io::Error::other)?;
        let mut hash = Sha256::new();
        if file.metadata()?.len() > 0 {
            eprintln!("Checking {}", self.name());
        }
        let mut count = io::copy(&mut file, &mut hash)?;
        for attempt in 1..=3 {
            if self.sha.is_some() && self.valid(hash.clone(), count) {
                break;
            }
            eprintln!(
                "Downloading {} ({} MiB already saved)",
                self.name(),
                count >> 20
            );
            match self.transfer(agent, &mut file, &mut count, &mut hash) {
                Ok(()) => break,
                Err(e) if attempt < 3 => eprintln!("Retrying: {e}"),
                Err(e) => {
                    return Err(io::Error::other(format!(
                        "{}: {e}. Rerun to resume",
                        self.name()
                    )))
                }
            }
        }
        file.sync_all()?;
        fs::rename(part, &dest)?;
        eprintln!("Ready {} ({} bytes)", self.name(), count);
        Ok(dest)
    }

    fn transfer(
        &self,
        agent: &ureq::Agent,
        file: &mut File,
        count: &mut u64,
        hash: &mut Sha256,
    ) -> io::Result<()> {
        let mut response = get(agent, &self.url, *count).map_err(io::Error::other)?;
        let header = |key: &str| response.headers().get(key)?.to_str().ok();
        let total = match response.status().as_u16() {
            200 => {
                file.set_len(0)?;
                *count = 0;
                *hash = Sha256::new();
                header("content-length")
                    .and_then(|s| s.parse().ok())
                    .or(self.size)
            }
            206 => {
                let range = header("content-range")
                    .and_then(|s| s.strip_prefix(&format!("bytes {count}-")))
                    .and_then(|s| s.split_once('/'))
                    .and_then(|(end, total)| {
                        Some((end.parse::<u64>().ok()?, total.parse::<u64>().ok()?))
                    });
                match range {
                    Some((end, total)) if end >= *count && end.checked_add(1) == Some(total) => {
                        Some(total)
                    }
                    _ => return Err(io::Error::other("invalid Content-Range")),
                }
            }
            416 => {
                file.set_len(0)?;
                *count = 0;
                *hash = Sha256::new();
                return Err(io::Error::other("invalid partial file, restarting"));
            }
            code => return Err(io::Error::other(format!("HTTP {code}"))),
        };
        if self.size.is_some() && total != self.size {
            return Err(io::Error::other("unexpected remote size"));
        }
        if total.is_none() && self.sha.is_none() {
            return Err(io::Error::other("missing size and SHA-256"));
        }
        let progress = |bytes: u64| {
            if let Some(total) = total {
                eprintln!("  {bytes} / {total} bytes");
            } else {
                eprintln!("  {bytes} bytes");
            }
        };
        progress(*count);
        let mut reader = response.body_mut().as_reader();
        let mut buf = vec![0; 256 * 1024];
        let mut last = std::time::Instant::now();
        let mut sample = last;
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            if total.is_some_and(|t| t.saturating_sub(*count) < n as u64) {
                return Err(io::Error::other("oversized response"));
            }
            file.write_all(&buf[..n])?;
            hash.update(&buf[..n]);
            *count += n as u64;
            if sample.elapsed().as_millis() >= 500 {
                progress(*count);
                sample = std::time::Instant::now();
            }
            if last.elapsed().as_secs() >= 2 {
                eprintln!(
                    "  {} MiB{}",
                    *count >> 20,
                    total
                        .map(|t| format!(" / {} MiB", t >> 20))
                        .unwrap_or_default()
                );
                last = std::time::Instant::now();
            }
        }
        if total.is_some_and(|n| n != *count) {
            return Err(io::Error::other("truncated response"));
        }
        progress(*count);
        if self.sha.is_some() {
            eprintln!("Verifying SHA-256 {}", self.name());
        }
        if !self.valid(hash.clone(), *count) {
            file.set_len(0)?;
            *count = 0;
            *hash = Sha256::new();
            return Err(io::Error::other("empty file or SHA-256 mismatch"));
        }
        Ok(())
    }
}

/// The engine opens the first shard and resolves its siblings by filename.
/// A paired preset ends with a separate draft GGUF, never concatenate these files.
pub fn fetch_set(
    agent: &ureq::Agent,
    dir: &Path,
    files: &[Weight],
    paired: bool,
) -> io::Result<(PathBuf, Option<PathBuf>)> {
    let mut paths = files
        .iter()
        .enumerate()
        .map(|(i, w)| w.fetch(agent, dir, i + 1, files.len()))
        .collect::<io::Result<Vec<_>>>()?;
    let draft = if paired { paths.pop() } else { None };
    let target = paths
        .into_iter()
        .next()
        .ok_or_else(|| io::Error::other("missing target"))?;
    Ok((target, draft))
}
