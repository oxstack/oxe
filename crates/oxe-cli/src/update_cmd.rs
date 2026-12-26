//! Release verification precedes execution of any staged binary.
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
const USAGE: &str = "oxe update [--channel stable|dev] [--check] [--if-idle] [--version vX.Y.Z] [--force] [--no-restart]
           [--prefix DIR] [--base-url URL]
           [--require-attestation | --allow-unverified-provenance]
Default: saved channel or stable. --check never saves a selection.
A successful --channel switch is saved, even when switching to an older release. --force allows reinstalls and downgrades.
Provenance requires a release bundle and gh attestation verify by default.
Stable macOS updates without gh verify Apple Developer ID signatures unless --require-attestation is set.
Dev updates always require gh. Only stable Linux mirrors support --allow-unverified-provenance.
Only use a trusted mirror. SHA256SUMS is always required.
Stable Linux ARM64 updates also sync a writable Arcade bundle under the same prefix.
Versioned CLI installs retain the active version and rollback targets.";

#[path = "update_path.rs"]
mod update_path;
#[cfg(target_os = "linux")]
use update_path::linux_arcade;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Channel {
    Stable,
    Dev,
}

impl Channel {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "stable" => Ok(Self::Stable),
            "dev" => Ok(Self::Dev),
            _ => Err("expected channel stable or dev".into()),
        }
    }

    fn saved(prefix: &Path) -> Result<Self> {
        match File::open(update_path::read_path(
            update_path::channel_file()?,
            || Ok(prefix.to_owned()),
        )?) {
            Ok(file) => {
                let mut value = String::new();
                file.take(32).read_to_string(&mut value)?;
                if value.len() == 32 {
                    return Err("invalid saved channel".into());
                }
                Self::parse(value.trim())
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Self::Stable),
            Err(e) => Err(e.into()),
        }
    }

    fn signer(self) -> &'static str {
        match self {
            Self::Stable => "oxstack/oxe/.github/workflows/release.yml",
            Self::Dev => "oxstack/oxe/.github/workflows/dev-build.yml",
        }
    }
}

// Only the two release forms emitted by tools/ci/dev_version.py are supported.
// Compare precedence numerically and keep the SHA solely for build identity.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Release {
    Dev(u64),
    Stable,
}

#[derive(Debug, PartialEq, Eq)]
struct Version<'a> {
    precedence: ([u64; 3], Release),
    sha: Option<&'a str>,
}

impl Version<'_> {
    fn channel(&self) -> Channel {
        match self.precedence.1 {
            Release::Dev(_) => Channel::Dev,
            Release::Stable => Channel::Stable,
        }
    }

    fn update_from(&self, current: &Self, explicit: bool) -> bool {
        self.precedence > current.precedence
            || (self.precedence == current.precedence && self.sha != current.sha)
            || (explicit && self.channel() != current.channel())
    }
}

fn number(part: &str) -> Result<u64> {
    let n: u64 = part.parse()?;
    if n.to_string() != part {
        return Err("noncanonical release number".into());
    }
    Ok(n)
}

fn version(s: &str) -> Result<Version<'_>> {
    let (core, release, sha) = match s.split_once("-dev.") {
        None => (s, Release::Stable, None),
        Some((core, suffix)) => {
            let (count, sha) = match suffix.split_once(['+', '.']) {
                Some((count, sha))
                    if sha.len() == 7 && sha.bytes().all(|b| b.is_ascii_hexdigit()) =>
                {
                    (count, Some(sha))
                }
                Some(_) => return Err("expected seven hexadecimal SHA digits".into()),
                None => (suffix, None),
            };
            (core, Release::Dev(number(count)?), sha)
        }
    };
    let mut fields = core.split('.');
    let mut v = [0; 3];
    for n in &mut v {
        *n = number(fields.next().ok_or("expected X.Y.Z")?)?;
    }
    if fields.next().is_some() {
        return Err("expected X.Y.Z".into());
    }
    Ok(Version {
        precedence: (v, release),
        sha,
    })
}

fn release_tag(json: &serde_json::Value, channel: Channel, platform: &str) -> Result<String> {
    let tag = json["tag_name"].as_str().ok_or("missing tag_name")?;
    if channel == Channel::Stable {
        return Ok(tag.to_owned());
    }
    if tag != "dev" {
        return Err("expected dev release".into());
    }
    let suffix = format!("-{platform}-aarch64.tar.gz");
    let mut assets = json["assets"]
        .as_array()
        .ok_or("missing assets")?
        .iter()
        .filter_map(|asset| {
            asset["name"]
                .as_str()?
                .strip_prefix("oxe-v")?
                .strip_suffix(&suffix)
        });
    let build = assets.next().ok_or("missing dev archive")?;
    if assets.next().is_some() || build.contains('+') || version(build)?.sha.is_none() {
        return Err("ambiguous or invalid dev archive".into());
    }
    Ok(format!("v{build}"))
}

fn curl(url: &str, archive: bool) -> Command {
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
        "-A",
        "oxe-update",
        "--url",
        url,
    ]);
    if archive {
        c.args([
            "--fail", // Keep HTTP error bodies out of partial archives.
            "--speed-limit",
            "10240",
            "--speed-time",
            "60",
            "--max-time",
            "900",
            "--continue-at",
            "-",
        ]);
    } else {
        c.args(["--max-time", "180", "--retry", "2"]);
    }
    c
}

fn download(root: &str, name: &str, stage: &Path, optional: bool) -> Result<bool> {
    let archive = name.ends_with(".tar.gz");
    let path = stage.join(name);
    let url = format!("{root}/{name}");
    let limit = if archive { 536870912 } else { 4194304 };
    // curl's internal retries can truncate -o back to the initial offset.
    // Relaunch it for archives so -C - measures the bytes actually received.
    let mut retries = if archive { 2 } else { 0 };
    loop {
        let resume = archive && path.metadata().is_ok_and(|m| m.len() > 0);
        let output = curl(&url, archive)
            .arg("--max-filesize")
            .arg(limit.to_string())
            .args(["-w", "%{http_code}", "-o"])
            .arg(&path)
            .output()?;
        let code = output.stdout.as_slice();
        if output.status.success() {
            if (code == b"200" || (resume && code == b"206")) && path.metadata()?.len() <= limit {
                return Ok(true);
            }
            if optional && code == b"404" {
                return Ok(false);
            }
        }
        let transient = matches!(code, b"408" | b"429" | b"500" | b"502" | b"503" | b"504");
        let restart = resume && !transient && (code == b"416" || output.status.code() == Some(33));
        if retries > 0
            && (restart
                || transient
                || matches!(
                    output.status.code(),
                    Some(6 | 7 | 18 | 28 | 52 | 55 | 56 | 92)
                ))
        {
            if restart && path.exists() {
                // The source cannot serve this range. Retry from zero.
                fs::remove_file(&path)?;
            }
            retries -= 1;
            std::thread::sleep(Duration::from_secs(1));
            continue;
        }
        return Err(format!(
            "download {name} failed (HTTP {}): {}",
            String::from_utf8_lossy(code),
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
}

fn arcade_cli(exe: &Path) -> bool {
    exe.ends_with("OXE Arcade.app/Contents/MacOS/oxe")
}

#[derive(Debug, PartialEq, Eq)]
enum Verification {
    Attested,
    Apple,
    ChecksumOnly,
}

fn without_gh(
    channel: Channel,
    require: bool,
    allow_unverified: bool,
    macos: bool,
) -> Result<Verification> {
    if channel == Channel::Stable && !require {
        if macos {
            return Ok(Verification::Apple);
        }
        if allow_unverified {
            return Ok(Verification::ChecksumOnly);
        }
    }
    Err("gh unavailable, install GitHub CLI for gh attestation verify".into())
}

fn signing_team<'a>(info: &'a str, expected: Option<&str>) -> Result<&'a str> {
    let mut teams = info
        .lines()
        .filter_map(|l| l.strip_prefix("TeamIdentifier="));
    let team = teams
        .next()
        .filter(|s| s.len() == 10 && s.bytes().all(|c| c.is_ascii_alphanumeric()))
        .ok_or("missing or invalid Apple signing team")?;
    if teams.next().is_some()
        || !info.lines().any(|l| {
            l.strip_prefix("Authority=Developer ID Application: ")
                .is_some_and(|s| !s.trim().is_empty())
        })
    {
        return Err("expected a Developer ID Application signature".into());
    }
    if let Some(expected) = expected {
        if team != expected {
            return Err("Apple signing team changed".into());
        }
        if !info.lines().any(|l| {
            l.strip_prefix("Timestamp=")
                .is_some_and(|s| !s.trim().is_empty())
        }) {
            return Err("missing secure timestamp".into());
        }
        if !info.lines().any(|l| {
            l.split_whitespace()
                .any(|f| f.starts_with("flags=") && f.ends_with("(runtime)"))
        }) {
            return Err("missing hardened runtime".into());
        }
    }
    Ok(team)
}

fn codesign(path: &Path, expected: Option<&str>) -> Result<String> {
    // Require an Apple trust anchor in addition to checking the displayed identity.
    let status = Command::new("/usr/bin/codesign")
        .args([
            "--verify",
            "--strict",
            "--verbose=2",
            "-R=anchor apple generic",
        ])
        .arg(path)
        .status()?;
    if !status.success() {
        return Err(format!("invalid signature on {}", path.display()).into());
    }
    let details = Command::new("/usr/bin/codesign")
        .arg("-dvvv")
        .arg(path)
        .output()?;
    if !details.status.success() {
        return Err(format!("cannot inspect signature on {}", path.display()).into());
    }
    Ok(signing_team(std::str::from_utf8(&details.stderr)?, expected)?.to_owned())
}

fn verify(
    channel: Channel,
    stage: &Path,
    asset: &str,
    bundle: Option<&str>,
    require: bool,
    allow_unverified: bool,
) -> Result<Verification> {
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
                channel.signer(),
            ])
            .status()
        {
            Ok(s) if s.success() => Ok(Verification::Attested),
            Err(e) if e.kind() == io::ErrorKind::NotFound => without_gh(
                channel,
                require,
                allow_unverified,
                cfg!(target_os = "macos"),
            ),
            _ => Err("gh attestation verification failed".into()),
        }
    } else if allow_unverified && channel == Channel::Stable && cfg!(target_os = "linux") {
        Ok(Verification::ChecksumOnly)
    } else {
        Err("release provenance missing".into())
    }
}

fn extract(stage: &Path, stem: &str) -> Result<Vec<&'static str>> {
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
    Ok(files)
}

fn check_versions(stage: &Path, expected: &str) -> Result<()> {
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
    Ok(())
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
    pub fn restart(_changed: bool) -> Result<()> {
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
    pub fn restart(changed: bool) -> Result<()> {
        let label = target()?;
        if changed {
            // kickstart reuses the cached ProgramArguments and environment.
            let path = server::upgrade::unit_path().ok_or("missing LaunchAgent path")?;
            let (domain, _) = label.rsplit_once('/').ok_or("invalid launch domain")?;
            if active()?
                && !Command::new("launchctl")
                    .args(["bootout", &label])
                    .status()?
                    .success()
            {
                return Err("launchctl bootout failed".into());
            }
            if !Command::new("launchctl")
                .args(["bootstrap", domain])
                .arg(path)
                .status()?
                .success()
            {
                return Err("launchctl bootstrap failed".into());
            }
            return Ok(());
        }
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
    save: Option<Channel>,
) -> Result<()> {
    let names = if files.is_empty() {
        Vec::new()
    } else {
        stage_layout(prefix, stage, files, tag)?
    };
    let mut changed = Vec::new();
    let mut attempted = false;
    let mut unit = None;
    let mut catalogue = None;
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
        if !names.is_empty() && version(tag.trim_start_matches('v'))?.precedence.0 >= [0, 9, 0] {
            if restart.is_some() {
                unit = server::upgrade::migrate_unit()?;
            }
            if unit.is_some() {
                server::upgrade::reload()?;
            }
            catalogue = server::upgrade::migrate_models()?;
        }
        if let Some(url) = restart {
            attempted = true;
            service::restart(unit.is_some())?;
            healthy(url)?;
        }
        if let Some(channel) = save {
            update_path::write_channel(
                &update_path::channel_file()?,
                matches!(channel, Channel::Dev),
            )?;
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
        if let Some(change) = catalogue {
            if let Err(e) = change.restore() {
                failures.push(format!("models.toml: {e}"));
            }
        }
        let reload = unit.is_some();
        if let Some(change) = unit {
            if let Err(e) = server::upgrade::restore(change) {
                failures.push(e.to_string());
            }
        }
        if attempted {
            if let Err(e) = service::restart(reload) {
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

fn prune_versions(prefix: &Path, tag: &str) -> Result<()> {
    let lib = prefix.join("lib/oxe");
    if !lib.symlink_metadata()?.is_dir() {
        return Err("expected a real version directory".into());
    }
    let lib = lib.canonicalize()?;
    let active = lib.join(tag);
    let mut protected = vec![active.clone()];
    for exe in ["oxe", "oxe-server"] {
        let live = prefix.join("bin").join(exe);
        // Manual flat installs have no updater-owned versions to prune.
        if !live.is_symlink() || live.canonicalize()? != active.join(exe) {
            return Ok(());
        }
        let prev = live.with_file_name(format!("{exe}.prev"));
        if prev.is_symlink() {
            let link = prev.parent().unwrap().join(fs::read_link(&prev)?);
            let parent = link.parent().ok_or("rollback target has no parent")?;
            for target in [parent.canonicalize()?, prev.canonicalize()?] {
                if let Ok(rel) = target.strip_prefix(&lib) {
                    if let Some(Component::Normal(dir)) = rel.components().next() {
                        protected.push(lib.join(dir));
                    }
                }
            }
        }
    }
    let active_version = version(tag.strip_prefix('v').ok_or("invalid active version tag")?)?;
    for entry in fs::read_dir(lib)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(candidate) = name.to_str().and_then(|s| s.strip_prefix('v')) else {
            continue;
        };
        let path = entry.path();
        if version(candidate).is_ok_and(|v| v.precedence < active_version.precedence)
            && entry.file_type()?.is_dir()
            && !protected.contains(&path)
        {
            if let Err(e) = fs::remove_dir_all(&path) {
                eprintln!("Cannot prune OXE {candidate}: {e}");
            }
        }
    }
    Ok(())
}

#[test]
fn prunes_only_older_unreferenced_versions() {
    let dir = tempfile::tempdir().unwrap();
    let prefix = dir.path();
    let bin = prefix.join("bin");
    let lib = prefix.join("lib/oxe");
    fs::create_dir(&bin).unwrap();
    let removed = ["v0.9.9", "v0.10.1-dev.10.abcdef1", "v0.1.0"];
    let retained = [
        "v0.10.1", "v0.10.0", "v0.9.8", "v0.9.7", "v0.11.0", "vbroken", "dsp",
    ];
    for tag in removed.into_iter().chain(retained) {
        fs::create_dir_all(lib.join(tag)).unwrap();
    }
    for exe in ["oxe", "oxe-server"] {
        let file = lib.join("v0.10.1").join(exe);
        fs::write(&file, exe).unwrap();
        symlink(file, bin.join(exe)).unwrap();
    }
    fs::write(lib.join("update-channel"), "stable").unwrap();
    fs::write(lib.join("dsp/firmware"), "keep").unwrap();
    fs::write(lib.join("v0.10.0/oxe"), "rollback CLI").unwrap();
    fs::write(lib.join("v0.9.7/oxe-server"), "rollback server").unwrap();
    symlink("../v0.9.7/oxe-server", lib.join("v0.9.8/oxe-server")).unwrap();
    symlink(lib.join("v0.10.0/oxe"), bin.join("oxe.prev")).unwrap();
    symlink("../lib/oxe/v0.9.8/oxe-server", bin.join("oxe-server.prev")).unwrap();
    symlink(lib.join("dsp"), lib.join("v0.2.0")).unwrap();
    symlink("../dsp/firmware", lib.join("v0.9.9/firmware")).unwrap();
    fs::write(lib.join("v0.3.0"), "not a directory").unwrap();

    prune_versions(prefix, "v0.10.1").unwrap();
    assert!(removed.iter().all(|tag| !lib.join(tag).exists()));
    assert!(retained.iter().all(|tag| lib.join(tag).is_dir()));
    assert_eq!(
        fs::read_to_string(bin.join("oxe.prev")).unwrap(),
        "rollback CLI"
    );
    assert_eq!(
        fs::read_to_string(bin.join("oxe-server.prev")).unwrap(),
        "rollback server"
    );
    assert_eq!(
        fs::read_to_string(lib.join("dsp/firmware")).unwrap(),
        "keep"
    );
    assert_eq!(
        fs::read_to_string(lib.join("update-channel")).unwrap(),
        "stable"
    );
    assert!(lib.join("v0.2.0").is_symlink());
    assert!(lib.join("v0.3.0").is_file());
}

#[test]
fn pruning_requires_both_active_links_and_resolvable_rollback() {
    let dir = tempfile::tempdir().unwrap();
    let prefix = dir.path();
    let bin = prefix.join("bin");
    let active = prefix.join("lib/oxe/v1.0.0");
    let older = prefix.join("lib/oxe/v0.9.0");
    for path in [&bin, &active, &older] {
        fs::create_dir_all(path).unwrap();
    }
    for exe in ["oxe", "oxe-server"] {
        fs::write(active.join(exe), exe).unwrap();
    }
    symlink(active.join("oxe"), bin.join("oxe")).unwrap();
    fs::write(bin.join("oxe-server"), "flat install").unwrap();
    prune_versions(prefix, "v1.0.0").unwrap();
    assert!(older.exists());

    fs::remove_file(bin.join("oxe-server")).unwrap();
    symlink(active.join("oxe-server"), bin.join("oxe-server")).unwrap();
    symlink("../lib/oxe/v0.9.0/oxe", bin.join("oxe.prev")).unwrap();
    assert!(prune_versions(prefix, "v1.0.0").is_err());
    assert!(older.exists());
}

#[cfg(target_os = "linux")]
struct ArcadeUpdate {
    installed: linux_arcade::Version,
    target: linux_arcade::Version,
}

#[cfg(target_os = "linux")]
impl ArcadeUpdate {
    fn detect(prefix: &Path, channel: Channel, build: &str) -> Result<Option<Self>> {
        if env::consts::ARCH != "aarch64"
            || channel != Channel::Stable
            || !linux_arcade::writable(prefix)
        {
            return Ok(None);
        }
        Ok(Some(Self {
            installed: linux_arcade::installed(prefix)?,
            target: linux_arcade::Version::parse(build)?,
        }))
    }

    fn status(&self) -> &'static str {
        use std::cmp::Ordering;
        match self.installed.cmp(&self.target) {
            Ordering::Less => "update available",
            Ordering::Equal => "up to date",
            Ordering::Greater => "installed version is newer",
        }
    }

    fn stage(&self, prefix: &Path, root: &str) -> Result<Option<linux_arcade::Staged>> {
        if self.installed >= self.target {
            return Ok(None);
        }
        Ok(Some(linux_arcade::stage(
            prefix,
            self.target,
            |name, dir| download(root, name, dir, false).map(|_| ()),
        )?))
    }
}

pub fn run(args: &[String]) -> Result<()> {
    let (mut check, mut force, mut if_idle, mut no_restart, mut require) =
        (false, false, false, false, false);
    let mut allow_unverified = false;
    let mut prefix = None;
    let mut tag = None;
    let mut selection = None;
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
            "--channel" => selection = Some(Channel::parse(&value()?)?),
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
    let exe = env::current_exe()?.canonicalize()?;
    #[cfg(target_os = "linux")]
    if !check && update_path::linux_arcade_cli(&exe) {
        return Err(update_path::BUNDLE_GUIDANCE.into());
    }
    if cfg!(target_os = "macos") && arcade_cli(&exe) {
        let guidance = "Update this bundled CLI from OXE Arcade → Settings → Install & Restart";
        if !check {
            return Err(guidance.into());
        }
        eprintln!("{guidance}");
    }
    let prefix = match prefix {
        Some(p) => p,
        None => update_path::prefix(&exe)?,
    };
    let platform = match env::consts::OS {
        "linux" => "linux",
        "macos" => "darwin",
        _ => return Err("updates require Linux or macOS arm64".into()),
    };
    let pinned = tag.is_some();
    let channel = match selection {
        Some(Channel::Dev) if pinned => return Err("--version conflicts with --channel dev".into()),
        Some(c) => c,
        None if pinned => Channel::Stable,
        None => match env::var("OXE_UPDATE_CHANNEL") {
            Ok(value) => Channel::parse(&value)?,
            Err(env::VarError::NotPresent) => Channel::saved(&prefix)?,
            Err(e) => return Err(e.into()),
        },
    };
    let tag = match tag {
        Some(tag) => tag,
        None => {
            let api = base
                .as_deref()
                .unwrap_or("https://api.github.com/repos/oxstack/oxe/releases")
                .trim_end_matches('/');
            let endpoint = match channel {
                Channel::Stable => "latest",
                Channel::Dev => "tags/dev",
            };
            let out = curl(&format!("{api}/{endpoint}"), false)
                .args(["-f", "--max-filesize", "4194304"])
                .output()?;
            if !out.status.success() {
                return Err(format!(
                    "release lookup failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                )
                .into());
            }
            release_tag(&serde_json::from_slice(&out.stdout)?, channel, platform)?
        }
    };
    let build = tag.strip_prefix('v').ok_or("expected vX.Y.Z")?;
    let target = version(build)?;
    if target.channel() != channel {
        return Err("unexpected release channel".into());
    }
    let current = version(crate::build_version())?;
    let update = target.update_from(&current, selection.is_some() && !pinned);
    let equal = target == current;
    println!(
        "Installed v{}, target {tag}: {}",
        crate::build_version(),
        if update {
            "update available"
        } else if equal {
            "up to date"
        } else {
            "installed version is newer"
        }
    );
    #[cfg(target_os = "linux")]
    let detect_arcade = || match ArcadeUpdate::detect(&prefix, channel, build) {
        Ok(arcade) => arcade,
        Err(e) => {
            eprintln!("Cannot check installed OXE Arcade version: {e}");
            None
        }
    };
    #[cfg(target_os = "linux")]
    let (arcade_work, arcade_upgrade) = detect_arcade().map_or((false, false), |arcade| {
        println!(
            "OXE Arcade v{}, target {tag}: {}",
            arcade.installed,
            arcade.status()
        );
        (
            arcade.installed <= arcade.target,
            arcade.installed < arcade.target,
        )
    });
    #[cfg(not(target_os = "linux"))]
    let (arcade_work, arcade_upgrade) = (false, false);
    if check || (!force && equal && selection.is_none() && !arcade_work) {
        return Ok(());
    }
    let engine = update || force;
    if !engine && !equal && (pinned || !arcade_upgrade) {
        return Err("downgrade requires --force".into());
    }
    if env::consts::ARCH != "aarch64" {
        return Err("updates require Linux or macOS arm64".into());
    }
    let url = if if_idle || (engine && !no_restart) {
        router()?
    } else {
        String::new()
    };
    if if_idle && !idle(&url, !no_restart && service::active()?) {
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    let _lock = update_path::lock(&prefix)?;
    #[cfg(not(target_os = "linux"))]
    let _lock = {
        let lock = File::open(&prefix)?;
        lock.try_lock()
            .map_err(|e| format!("cannot lock install prefix: {e}"))?;
        lock
    };
    let download_tag = if channel == Channel::Dev { "dev" } else { &tag };
    let root = format!(
        "{}/download/{download_tag}",
        base.as_deref().unwrap_or(GITHUB).trim_end_matches('/')
    );
    let stage = if engine {
        let path = prefix.join(format!(".oxe-update-staging-{}", std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&path)?;
        Some(Stage(path))
    } else {
        None
    };
    let mut files = Vec::new();
    if let Some(stage) = &stage {
        let stem = format!("oxe-{tag}-{platform}-aarch64");
        let asset = format!("{stem}.tar.gz");
        let bundle = format!("oxe-{tag}.provenance.jsonl");
        download(&root, "SHA256SUMS", &stage.0, false)?;
        download(&root, &asset, &stage.0, false)?;
        let present = download(&root, &bundle, &stage.0, true)?;
        let verification = verify(
            channel,
            &stage.0,
            &asset,
            present.then_some(bundle.as_str()),
            require,
            allow_unverified,
        )?;
        // CI uses '+' for build metadata and '.' in GitHub asset names.
        let expected = match channel {
            Channel::Stable => build.to_owned(),
            Channel::Dev => {
                let (pre, sha) = build.rsplit_once('.').ok_or("missing dev SHA")?;
                format!("{pre}+{sha}")
            }
        };
        files = extract(&stage.0, &stem)?;
        match verification {
            Verification::Attested => {}
            Verification::ChecksumOnly => {
                eprintln!("release provenance unavailable, verified SHA-256 only")
            }
            Verification::Apple => {
                let team = codesign(&exe, None).map_err(|e| format!(
                "gh unavailable, updates require gh attestation verify or a Developer ID signed install ({e})"
            ))?;
                for file in &files {
                    codesign(&stage.0.join(file), Some(&team))?;
                }
                eprintln!(
                    "gh unavailable, verified SHA-256 and matching Apple Developer ID signatures"
                );
            }
        }
        // Both executables must be authenticated before either version probe runs.
        check_versions(&stage.0, &expected)?;
    }
    // The desktop updater shares this lock. Re-read the bundle version after
    // acquiring it so an earlier check can never cause a downgrade.
    #[cfg(target_os = "linux")]
    let arcade = if arcade_work { detect_arcade() } else { None };
    #[cfg(target_os = "linux")]
    let staged_arcade = arcade.as_ref().map(|arcade| arcade.stage(&prefix, &root));
    let restart = (engine || if_idle) && !no_restart && service::active()?;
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
    if engine || (equal && selection.is_some()) {
        install(
            &prefix,
            stage
                .as_ref()
                .map_or(prefix.as_path(), |stage| stage.0.as_path()),
            &files,
            &tag,
            (engine && restart).then_some(url.as_str()),
            selection,
        )?;
        if engine {
            println!("Installed {tag}");
            if prefix.join("bin/oxe").is_symlink() {
                if let Err(e) = prune_versions(&prefix, &tag) {
                    eprintln!("Cannot prune old OXE versions: {e}");
                }
            }
        }
    }
    #[cfg(target_os = "linux")]
    if let Some((arcade, staged)) = arcade.zip(staged_arcade) {
        if let Some(staged) = staged? {
            staged.install(&prefix, arcade.target)?;
            println!("Installed OXE Arcade v{}", arcade.target);
        } else if arcade.installed == arcade.target {
            linux_arcade::deduplicate(&prefix, &prefix, arcade.target);
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn catalogue_rollback_and_deferred_unit() {
    // Isolate XDG and the service manager from other tests.
    if env::var_os("TEST_UPDATER_CHILD").is_none() {
        let dir = tempfile::tempdir().unwrap();
        assert!(std::process::Command::new(env::current_exe().unwrap())
            .arg("catalogue_rollback_and_deferred_unit")
            .env("TEST_UPDATER_CHILD", "1")
            .env("XDG_CONFIG_HOME", dir.path())
            .env("PATH", dir.path())
            .status()
            .unwrap()
            .success());
        return;
    }
    let root = PathBuf::from(env::var_os("XDG_CONFIG_HOME").unwrap());
    assert!(root.is_absolute() && fs::read_dir(&root).unwrap().next().is_none());
    let models = root.join("oxe/models.toml");
    let unit = server::upgrade::unit_path().unwrap();
    fs::create_dir_all(models.parent().unwrap()).unwrap();
    fs::create_dir_all(unit.parent().unwrap()).unwrap();
    let original = "[models.chat]\nmode='fast'\n";
    let service =
        "# Managed by oxe install.sh\nExecStart=server --engine qwen4 --spec-type mtp --draft 3";
    fs::write(&models, original).unwrap();
    fs::write(&unit, service).unwrap();
    let stage = root.join("stage");
    fs::create_dir_all(&stage).unwrap();
    let run = |channel| {
        fs::write(stage.join("exe"), "new").unwrap();
        install(&root, &stage, &["exe"], "v0.9.0", None, channel)
    };
    fs::create_dir(root.join("oxe/update-channel")).unwrap();
    assert!(run(Some(Channel::Dev))
        .unwrap_err()
        .to_string()
        .contains("rolled back"));
    assert_eq!(fs::read_to_string(&models).unwrap(), original);
    assert!(!root.join("exe").exists());
    run(None).unwrap();
    assert!(fs::read_to_string(&models).unwrap().contains("strict"));
    assert_eq!(fs::read_to_string(unit).unwrap(), service);
}

#[test]
fn stable_release_order() {
    assert!(version("0.7.0").unwrap().precedence < version("0.7.1").unwrap().precedence);
    assert!(version("0.7.9").unwrap().precedence < version("0.7.10").unwrap().precedence);
    for bad in ["0.7", "0.7.01", "0.7.1/../", "0.7.1-rc.1"] {
        assert!(version(bad).is_err());
    }
}

#[test]
fn dev_precedence_and_rebuilds() {
    let ordered = [
        "0.7.0",
        "0.7.1-dev.1",
        "0.7.1-dev.2",
        "0.7.1-dev.10",
        "0.7.1-dev.14",
        "0.7.1-dev.15",
        "0.7.1",
    ]
    .map(|v| version(v).unwrap());
    for pair in ordered.windows(2) {
        assert!(pair[1].update_from(&pair[0], false));
        assert!(!pair[0].update_from(&pair[1], false));
    }
    let a = version("0.7.1-dev.15.abc1234").unwrap();
    let b = version("0.7.1-dev.15.def5678").unwrap();
    assert_eq!(a, version("0.7.1-dev.15+abc1234").unwrap());
    assert!(!a.update_from(&a, false));
    assert!(a.update_from(&b, false) && b.update_from(&a, false));
    assert!(ordered[0].update_from(&a, true));
    assert!(a.update_from(&ordered[6], true));
    assert!(!ordered[1].update_from(&a, true));
    for bad in [
        "0.7.1-dev.01",
        "0.7.1-dev.2.xyz1234",
        "0.7.1-dev.3+12345678",
    ] {
        assert!(version(bad).is_err());
    }
}

#[test]
fn discover_dev_assets() {
    let mut json = serde_json::json!({"tag_name":"dev","assets":[
        {"name":"oxe-v0.7.1-dev.42.1a2b3c4-linux-aarch64.tar.gz"},
        {"name":"oxe-v0.7.1-dev.42.1a2b3c4-darwin-aarch64.tar.gz"},
        {"name":"SHA256SUMS"}
    ]});
    for platform in ["linux", "darwin"] {
        assert_eq!(
            release_tag(&json, Channel::Dev, platform).unwrap(),
            "v0.7.1-dev.42.1a2b3c4"
        );
    }
    json["assets"][1] = json["assets"][0].clone();
    for platform in ["linux", "darwin"] {
        assert!(release_tag(&json, Channel::Dev, platform).is_err());
    }
}

#[test]
fn arcade_terminal_link_resolves_to_bundle() {
    let tmp = tempfile::tempdir().unwrap();
    let exe = tmp
        .path()
        .join("Applications/OXE Arcade.app/Contents/MacOS/oxe");
    fs::create_dir_all(exe.parent().unwrap()).unwrap();
    fs::write(&exe, "").unwrap();
    let link = tmp.path().join("oxe");
    symlink(&exe, &link).unwrap();
    assert!(arcade_cli(&link.canonicalize().unwrap()));
    for other in [
        "/Applications/Other OXE Arcade.app/Contents/MacOS/oxe",
        "/Applications/OXE Arcade.app/Contents/MacOS/oxe-server",
        "/tmp/oxe/lib/oxe/v0.9.2/oxe",
    ] {
        assert!(!arcade_cli(Path::new(other)));
    }
}

#[test]
fn archive_curl_is_stall_bounded_and_resumable() {
    for name in [
        "oxe-v1-linux-aarch64.tar.gz",
        "oxe-arcade-v1-linux-aarch64.tar.gz",
        "SHA256SUMS",
        "oxe-v1.provenance.jsonl",
    ] {
        let url = format!("https://127.0.0.1/{name}");
        let archive = name.ends_with(".tar.gz");
        let cmd = curl(&url, archive);
        let args: Vec<_> = cmd.get_args().map(|a| a.to_str().unwrap()).collect();
        let value = |key| {
            args.windows(2)
                .find(|pair| pair[0] == key)
                .map(|pair| pair[1])
        };
        assert_eq!(args[0], "-q");
        assert_eq!(value("--proto"), Some("=https"));
        assert_eq!(
            value("--max-time"),
            Some(if archive { "900" } else { "180" })
        );
        assert_eq!(value("--speed-limit"), archive.then_some("10240"));
        assert_eq!(value("--speed-time"), archive.then_some("60"));
        assert_eq!(value("--continue-at"), archive.then_some("-"));
    }
}

#[test]
fn archive_download_resumes_partial_response() {
    use std::io::{BufRead, BufReader, Write};
    let server = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let root = format!("http://{}", server.local_addr().unwrap());
    let worker = std::thread::spawn(move || {
        for attempt in 0..3 {
            let (mut stream, _) = server.accept().unwrap();
            let headers = BufReader::new(&stream)
                .lines()
                .map(|line| line.unwrap())
                .take_while(|s| !s.is_empty())
                .collect::<Vec<_>>();
            assert_eq!(
                headers
                    .iter()
                    .any(|s| s.eq_ignore_ascii_case("range: bytes=3-")),
                attempt > 0
            );
            let response = match attempt {
                0 => "HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nabc",
                1 => "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\n\r\nbusy",
                _ => "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 3-5/6\r\nContent-Length: 3\r\n\r\ndef",
            };
            stream.write_all(response.as_bytes()).unwrap();
        }
    });
    let dir = tempfile::tempdir().unwrap();
    let name = "oxe-arcade-v1-linux-aarch64.tar.gz";
    assert!(download(&root, name, dir.path(), false).unwrap());
    worker.join().unwrap();
    assert_eq!(fs::read(dir.path().join(name)).unwrap(), b"abcdef");
}

#[test]
fn missing_gh_policy() {
    for macos in [false, true] {
        for allow in [false, true] {
            assert!(without_gh(Channel::Dev, false, allow, macos).is_err());
            assert!(without_gh(Channel::Stable, true, allow, macos).is_err());
        }
    }
    assert!(without_gh(Channel::Stable, false, false, false).is_err());
    assert_eq!(
        without_gh(Channel::Stable, false, false, true).unwrap(),
        Verification::Apple
    );
    assert_eq!(
        without_gh(Channel::Stable, false, true, true).unwrap(),
        Verification::Apple
    );
    assert_eq!(
        without_gh(Channel::Stable, false, true, false).unwrap(),
        Verification::ChecksumOnly
    );
}

#[test]
fn developer_id_requires_matching_team_and_release_signing_options() {
    let identity = "Authority=Developer ID Application: Example\nTeamIdentifier=TEST123456";
    let team = signing_team(identity, None).unwrap();
    let signed = format!("CodeDirectory v=20500 flags=0x10000(runtime) hashes=5+2\n{identity}\nTimestamp=Dec 1, 2026");
    assert_eq!(signing_team(&signed, Some(team)).unwrap(), team);
    assert!(signing_team(&signed, Some("OTHER12345")).is_err());
    for invalid in [
        signed.replace("Timestamp=Dec 1, 2026", ""),
        signed.replace("Dec 1, 2026", ""),
        signed.replace("(runtime)", ""),
        signed.replace("flags=", "other="),
    ] {
        assert!(signing_team(&invalid, Some(team)).is_err());
    }
    for invalid in [
        "Signature=adhoc\nTeamIdentifier=not set".into(),
        signed.replace("Developer ID Application", "Apple Development"),
        signed.replace(team, "SHORT"),
        signed.replace(team, "TEST12345!"),
        signed.replace("TeamIdentifier=", ""),
        format!("{signed}\nTeamIdentifier={team}"),
    ] {
        assert!(signing_team(&invalid, None).is_err());
        assert!(signing_team(&invalid, Some(team)).is_err());
    }
}
