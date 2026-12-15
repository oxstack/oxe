//! Release downloads use the same curl and gh tools as install.sh.
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{self, File},
    io::{self, Read},
    net::SocketAddr,
    os::unix::fs::{symlink, DirBuilderExt, PermissionsExt},
    path::{Component, Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const GITHUB: &str = "https://github.com/oxstack/oxe/releases";
const DSP: &str = "lib/oxe/dsp/liboxn_skel_v73.so";
const USAGE: &str = "oxe update [--check] [--if-idle] [--version vX.Y.Z] [--force] [--no-restart]
           [--prefix DIR] [--base-url URL]
           [--require-attestation | --allow-unverified-provenance]
Check or install the latest stable release. --force allows reinstalls and downgrades.
Provenance requires a release bundle and gh attestation verify by default.
Only use a trusted mirror. SHA256SUMS is always required.";

fn version(s: &str) -> Result<[u64; 3]> {
    let mut v = [0; 3];
    let mut fields = s.split('.');
    for n in &mut v {
        let part = fields.next().ok_or("expected X.Y.Z")?;
        *n = part.parse()?;
        if n.to_string() != part {
            return Err("noncanonical release number".into());
        }
    }
    if fields.next().is_some() {
        return Err("expected X.Y.Z".into());
    }
    Ok(v)
}

fn curl(url: &str) -> Command {
    let mut c = Command::new("curl");
    c.args([
        "-q",
        "-sSL",
        "--globoff",
        "--proto",
        if url.starts_with("https://") {
            "=https"
        } else {
            "=http,https"
        },
        "--connect-timeout",
        "10",
        "--max-time",
        "180",
        "--retry",
        "2",
        "-A",
        "oxe-update",
        "--url",
        url,
    ]);
    c
}

fn download(root: &str, name: &str, stage: &Path, optional: bool) -> Result<bool> {
    let output = curl(&format!("{root}/{name}"))
        .args([
            "--max-filesize",
            if name.ends_with(".gz") {
                "536870912"
            } else {
                "4194304"
            },
            "-w",
            "%{http_code}",
            "-o",
        ])
        .arg(stage.join(name))
        .output()?;
    if output.status.success() {
        if output.stdout == b"200" {
            return Ok(true);
        }
        if optional && output.stdout == b"404" {
            return Ok(false);
        }
    }
    Err(format!(
        "download {name} failed (HTTP {}): {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
    .into())
}

fn verify(stage: &Path, asset: &str, bundle: Option<&str>, allow_unverified: bool) -> Result<()> {
    let manifest = fs::read_to_string(stage.join("SHA256SUMS"))?;
    let mut matches = manifest.lines().filter_map(|line| {
        let mut f = line.split_whitespace();
        let hash = f.next()?;
        let name = f.next()?;
        (name.strip_prefix('*').unwrap_or(name) == asset && f.next().is_none()).then_some(hash)
    });
    let hash = matches.next().ok_or("missing SHA256SUMS entry")?;
    let mut sha = Sha256::new();
    io::copy(&mut File::open(stage.join(asset))?, &mut sha)?;
    if matches.next().is_some() || !hash.eq_ignore_ascii_case(&format!("{:x}", sha.finalize())) {
        return Err("SHA256SUMS mismatch or duplicate entry".into());
    }
    if let Some(bundle) = bundle {
        match Command::new("gh")
            .current_dir(stage)
            .args([
                "attestation",
                "verify",
                asset,
                "--bundle",
                bundle,
                "--repo",
                "oxstack/oxe",
                "--signer-workflow",
                "oxstack/oxe/.github/workflows/release.yml",
            ])
            .status()
        {
            Ok(s) if s.success() => (),
            Err(e) if e.kind() == io::ErrorKind::NotFound && allow_unverified => {
                eprintln!("gh unavailable, verified SHA-256 only")
            }
            _ => return Err("gh attestation verification failed or gh unavailable".into()),
        }
    } else if !allow_unverified {
        return Err("release provenance missing".into());
    } else {
        eprintln!("release provenance unavailable, verified SHA-256 only")
    }
    Ok(())
}

fn extract(stage: &Path, stem: &str, expected: &str) -> Result<Vec<&'static str>> {
    let gz = flate2::read::GzDecoder::new(File::open(stage.join(format!("{stem}.tar.gz")))?);
    let mut archive = tar::Archive::new(gz.take(1024 * 1024 * 1024));
    let root = Path::new(stem).join("usr");
    let mut files = vec!["bin/oxe", "bin/oxe-server"];
    // Never delegate path creation or metadata restoration to the archive.
    for entry in archive.entries()? {
        let mut entry = entry?;
        let path = entry.path()?;
        if path
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
            || !path.starts_with(stem)
        {
            return Err("unsafe archive path".into());
        }
        let kind = entry.header().entry_type();
        if kind.is_dir() {
            continue;
        }
        if !kind.is_file() {
            return Err("unsupported archive link or special file".into());
        }
        let Ok(rel) = path.strip_prefix(&root) else {
            continue;
        };
        if cfg!(target_os = "linux") && rel == Path::new(DSP) {
            files.push(DSP)
        }
        if !files.iter().any(|name| rel == Path::new(name)) {
            continue;
        }
        let out = stage.join(rel);
        fs::create_dir_all(out.parent().unwrap())?;
        let mut dest = File::create_new(out)?;
        if io::copy(&mut entry, &mut dest)? == 0 {
            return Err("empty release file".into());
        }
        dest.set_permissions(fs::Permissions::from_mode(0o755))?;
        dest.sync_all()?;
    }
    let mut gz = archive.into_inner();
    io::copy(&mut gz, &mut io::sink())?;
    if gz.limit() == 0 {
        return Err("archive too large".into());
    }
    for exe in ["oxe", "oxe-server"] {
        let out = Command::new(stage.join("bin").join(exe))
            .arg("--version")
            .output()?;
        if !out.status.success()
            || std::str::from_utf8(&out.stdout)?.trim() != format!("{exe} {expected}")
        {
            return Err(format!("staged {exe} --version failed or mismatched").into());
        }
    }
    Ok(files)
}

struct Stage(PathBuf);
impl Drop for Stage {
    fn drop(&mut self) {
        if let Err(e) = fs::remove_dir_all(&self.0) {
            eprintln!("staging cleanup failed: {e}")
        }
    }
}

fn router() -> Result<String> {
    let path = crate::models_cmd::default_config_path();
    let mut addr: SocketAddr = if path.try_exists()? {
        crate::models_cmd::Config::load(&path)?.listen.parse()?
    } else {
        "127.0.0.1:8090".parse()?
    };
    if addr.ip().is_unspecified() {
        addr.set_ip(if addr.is_ipv4() {
            std::net::Ipv4Addr::LOCALHOST.into()
        } else {
            std::net::Ipv6Addr::LOCALHOST.into()
        })
    }
    if !addr.ip().is_loopback() {
        return Err("update requires a loopback listener".into());
    }
    Ok(format!("http://{addr}"))
}

fn probe(url: &str, timeout: Duration) -> ureq::RequestBuilder<ureq::typestate::WithoutBody> {
    ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .timeout_global(Some(timeout))
        .build()
        .new_agent()
        .get(url)
}

fn idle(url: &str, running: bool) -> bool {
    let status = probe(&format!("{url}/_local/status"), Duration::from_secs(2)).call();
    let value = match status {
        Ok(mut resp) => resp
            .body_mut()
            .with_config()
            .limit(1024 * 1024)
            .read_to_vec()
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok()),
        Err(ureq::Error::Io(e)) if !running && e.kind() == io::ErrorKind::ConnectionRefused => {
            return true
        }
        Err(e) => {
            eprintln!("idle check: {e}");
            None
        }
    };
    if let Some(v) = value {
        if let Some(n) = v["active_requests"].as_u64() {
            if n == 0
                && v["queued_requests"].as_u64().unwrap_or(0) == 0
                && !v["busy"].as_bool().unwrap_or(false)
            {
                return true;
            }
            println!("Server busy, skipping update");
            return false;
        }
    }
    eprintln!("Cannot confirm idle (older or inaccessible server), skipping update");
    false
}

#[cfg(not(target_os = "macos"))]
mod service {
    use super::*;
    pub fn active() -> Result<bool> {
        match Command::new("systemctl")
            .args(["--user", "is-active", "--quiet", "oxe.service"])
            .output()
        {
            Ok(o) if o.status.success() => Ok(true),
            Ok(o) if matches!(o.status.code(), Some(3 | 4)) => Ok(false),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
            _ => Err("cannot query user systemd, use --no-restart for manual installs".into()),
        }
    }
    pub fn restart() -> Result<()> {
        if !Command::new("systemctl")
            .args(["--user", "restart", "oxe.service"])
            .status()?
            .success()
        {
            return Err("systemctl restart failed".into());
        }
        Ok(())
    }
}

#[cfg(target_os = "macos")]
mod service {
    use super::*;
    fn target() -> Result<String> {
        let uid = Command::new("id").arg("-u").output()?;
        if !uid.status.success() {
            return Err("cannot determine uid".into());
        }
        Ok(format!(
            "gui/{}/eu.oxstack.oxe",
            std::str::from_utf8(&uid.stdout)?.trim().parse::<u32>()?
        ))
    }
    pub fn active() -> Result<bool> {
        Ok(Command::new("launchctl")
            .args(["print", &target()?])
            .output()?
            .status
            .success())
    }
    pub fn restart() -> Result<()> {
        let label = target()?;
        // Avoid kickstart -k, allow the old process to terminate gracefully.
        let pid = || -> Result<Option<String>> {
            let out = Command::new("launchctl").args(["print", &label]).output()?;
            if !out.status.success() {
                return Err("LaunchAgent unavailable".into());
            }
            Ok(String::from_utf8(out.stdout)?
                .lines()
                .find_map(|l| l.trim().strip_prefix("pid = ").map(str::to_owned)))
        };
        if let Some(old) = pid()? {
            if !Command::new("launchctl")
                .args(["kill", "SIGTERM", &label])
                .status()?
                .success()
            {
                return Err("launchctl SIGTERM failed".into());
            }
            let deadline = Instant::now() + Duration::from_secs(120);
            while pid()?.as_ref() == Some(&old) {
                if Instant::now() >= deadline {
                    return Err("LaunchAgent stop timed out".into());
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        }
        if !Command::new("launchctl")
            .args(["kickstart", &label])
            .status()?
            .success()
        {
            return Err("launchctl kickstart failed".into());
        }
        Ok(())
    }
}

fn healthy(url: &str) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(20);
    let models = format!("{url}/v1/models");
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err("health check /v1/models timed out".into());
        }
        if probe(&models, left.min(Duration::from_secs(2)))
            .call()
            .is_ok_and(|r| r.status() == 200)
        {
            return Ok(());
        }
        std::thread::sleep(
            Duration::from_millis(250).min(deadline.saturating_duration_since(Instant::now())),
        );
    }
}

/// Mirror install.sh in staging so the same atomic replacement and rollback
/// cover versioned files (including --force reinstalls), shared DSP and links.
fn stage_layout(prefix: &Path, stage: &Path, files: &[&str], tag: &str) -> Result<Vec<String>> {
    let mut names = Vec::new();
    if prefix.join("bin/oxe").is_symlink() {
        let dest = format!("lib/oxe/{tag}");
        let dir = stage.join(&dest);
        fs::create_dir_all(&dir)?;
        let target = std::path::absolute(prefix)?.join(&dest);
        for exe in ["oxe", "oxe-server"] {
            let bin = stage.join("bin").join(exe);
            fs::rename(&bin, dir.join(exe))?;
            symlink(target.join(exe), bin)?;
            names.push(format!("{dest}/{exe}"));
        }
        if files.contains(&DSP) {
            let rel = DSP.strip_prefix("lib/oxe/").unwrap();
            fs::create_dir(dir.join("dsp"))?;
            fs::hard_link(stage.join(DSP), dir.join(rel))?;
            names.push(format!("{dest}/{rel}"));
        }
    }
    names.extend(files.iter().map(|name| name.to_string()));
    Ok(names)
}

fn install(
    prefix: &Path,
    stage: &Path,
    files: &[&str],
    tag: &str,
    restart: Option<&str>,
) -> Result<()> {
    let names = stage_layout(prefix, stage, files, tag)?;
    let mut changed = Vec::new();
    let mut attempted = false;
    let result = (|| -> Result<()> {
        for name in &names {
            let live = prefix.join(name);
            let mut dir = prefix.to_owned();
            for part in Path::new(name).parent().unwrap() {
                dir.push(part);
                if dir.is_symlink() {
                    return Err(format!("refusing symlink directory {}", dir.display()).into());
                }
                if !dir.try_exists()? {
                    fs::create_dir(&dir)?
                }
            }
            // Preserve the old inode or installer symlink before
            // replacing the live name. Never leave a gap in executable access.
            let backup = if live.is_symlink() || live.try_exists()? {
                let tmp = stage.join("backup");
                if live.is_symlink() {
                    symlink(fs::read_link(&live)?, &tmp)?;
                } else {
                    fs::hard_link(&live, &tmp)?;
                }
                let prev = prefix.join(format!("{name}.prev"));
                fs::rename(&tmp, &prev)?;
                // rename is a no-op if both names already refer to the same inode.
                if tmp.symlink_metadata().is_ok() {
                    fs::remove_file(&tmp)?
                }
                Some(prev)
            } else {
                None
            };
            fs::rename(stage.join(name), &live)?;
            changed.push((live, backup));
        }
        if let Some(url) = restart {
            attempted = true;
            service::restart()?;
            healthy(url)?;
        }
        Ok(())
    })();
    if let Err(error) = result {
        let mut failures = Vec::new();
        for (live, prev) in changed.into_iter().rev() {
            let r = match prev {
                Some(p) => fs::rename(p, &live),
                None => fs::remove_file(&live),
            };
            if let Err(e) = r {
                failures.push(format!("{}: {e}", live.display()))
            }
        }
        if attempted {
            if let Err(e) = service::restart() {
                failures.push(e.to_string())
            }
        }
        if !failures.is_empty() {
            return Err(format!("{error}, rollback errors: {}", failures.join(", ")).into());
        }
        return Err(format!("{error}, rolled back").into());
    }
    Ok(())
}

fn default_prefix() -> Result<PathBuf> {
    let exe = env::current_exe()?;
    let dir = exe.parent().ok_or("no executable directory")?;
    // install.sh resolves bin/oxe to lib/oxe/vX.Y.Z/oxe.
    if dir.parent().is_some_and(|p| p.ends_with("lib/oxe"))
        && dir
            .file_name()
            .is_some_and(|n| n.as_encoded_bytes().starts_with(b"v"))
    {
        return Ok(dir
            .ancestors()
            .nth(3)
            .ok_or("invalid install directory")?
            .into());
    }
    Ok(dir.parent().ok_or("missing prefix")?.into())
}

pub fn run(args: &[String]) -> Result<()> {
    let (mut check, mut force, mut if_idle, mut no_restart, mut require) =
        (false, false, false, false, false);
    let mut allow_unverified = false;
    let mut prefix = None;
    let mut tag = None;
    let mut base = env::var("OXE_UPDATE_BASE_URL").ok();
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .cloned()
                .ok_or_else(|| format!("missing argument for {flag}"))
        };
        match flag.as_str() {
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--check" => check = true,
            "--force" => force = true,
            "--no-restart" => no_restart = true,
            "--if-idle" => if_idle = true,
            "--require-attestation" => require = true,
            "--allow-unverified-provenance" => allow_unverified = true,
            "--prefix" => prefix = Some(PathBuf::from(value()?)),
            "--version" => tag = Some(value()?),
            "--base-url" => base = Some(value()?),
            _ => return Err(format!("unknown option {flag}\n{USAGE}").into()),
        }
    }
    if require && allow_unverified {
        return Err("--require-attestation conflicts with --allow-unverified-provenance".into());
    }
    if let Some(url) = &base {
        let uri: hyper::Uri = url.parse()?;
        if !(url.starts_with("https://")
            || (url.starts_with("http://")
                && matches!(uri.host(), Some("127.0.0.1" | "localhost" | "[::1]"))))
            || uri.query().is_some()
            || url.contains(['@', '\\'])
        {
            return Err("use an HTTPS mirror or loopback HTTP".into());
        }
        eprintln!("Warning: trusting a custom release source for downloads and checksums");
    }
    let tag = match tag {
        Some(tag) => tag,
        None => {
            let api = base
                .as_deref()
                .unwrap_or("https://api.github.com/repos/oxstack/oxe/releases")
                .trim_end_matches('/');
            let out = curl(&format!("{api}/latest"))
                .args(["-f", "--max-filesize", "4194304"])
                .output()?;
            if !out.status.success() {
                return Err(format!(
                    "latest release lookup failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                )
                .into());
            }
            serde_json::from_slice::<serde_json::Value>(&out.stdout)?["tag_name"]
                .as_str()
                .ok_or("missing tag_name")?
                .to_owned()
        }
    };
    let expected = tag.strip_prefix('v').ok_or("expected vX.Y.Z")?;
    let target = version(expected)?;
    let current = version(crate::build_version())?;
    println!(
        "Installed v{}, target {tag}: {}",
        crate::build_version(),
        if target > current {
            "update available"
        } else if target == current {
            "up to date"
        } else {
            "installed version is newer"
        }
    );
    if check || (!force && target == current) {
        return Ok(());
    }
    if target < current && !force {
        return Err("downgrade requires --force".into());
    }
    let platform = match (env::consts::OS, env::consts::ARCH) {
        ("linux", "aarch64") => "linux",
        ("macos", "aarch64") => "darwin",
        _ => return Err("updates require Linux or macOS arm64".into()),
    };
    let url = if if_idle || !no_restart {
        router()?
    } else {
        String::new()
    };
    if if_idle && !idle(&url, !no_restart && service::active()?) {
        return Ok(());
    }
    let prefix = match prefix {
        Some(p) => p,
        None => default_prefix()?,
    };
    let lock = File::open(&prefix)?;
    lock.try_lock()
        .map_err(|e| format!("cannot lock install prefix: {e}"))?;
    let path = prefix.join(format!(".oxe-update-staging-{}", std::process::id()));
    fs::DirBuilder::new().mode(0o700).create(&path)?;
    let stage = Stage(path);
    let stem = format!("oxe-{tag}-{platform}-aarch64");
    let asset = format!("{stem}.tar.gz");
    let bundle = format!("oxe-{tag}.provenance.jsonl");
    let root = format!(
        "{}/download/{tag}",
        base.as_deref().unwrap_or(GITHUB).trim_end_matches('/')
    );
    download(&root, "SHA256SUMS", &stage.0, false)?;
    download(&root, &asset, &stage.0, false)?;
    let present = download(&root, &bundle, &stage.0, true)?;
    verify(
        &stage.0,
        &asset,
        present.then_some(bundle.as_str()),
        allow_unverified,
    )?;
    let files = extract(&stage.0, &stem, expected)?;
    let restart = !no_restart && service::active()?;
    let _admission = if if_idle {
        let bin = File::open(prefix.join("bin"))?;
        match bin.try_lock() {
            Ok(()) => (),
            Err(fs::TryLockError::WouldBlock) => {
                println!("Server busy, skipping update");
                return Ok(());
            }
            Err(fs::TryLockError::Error(e)) => return Err(e.into()),
        }
        if !idle(&url, restart) {
            return Ok(());
        }
        Some(bin)
    } else {
        None
    };
    install(
        &prefix,
        &stage.0,
        &files,
        &tag,
        restart.then_some(url.as_str()),
    )?;
    println!("Installed {tag}");
    Ok(())
}

#[test]
fn stable_release_order() {
    assert!(version("0.7.0").unwrap() < version("0.7.1").unwrap());
    assert!(version("0.7.9").unwrap() < version("0.7.10").unwrap());
    for bad in ["0.7", "0.7.01", "0.7.1/../", "0.7.1-rc.1"] {
        assert!(version(bad).is_err());
    }
}
