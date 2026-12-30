//! One-shot checks for stable Arcade bundles and the standalone engine.
use crate::client::Result;
use std::process::Command;

#[derive(Clone)]
pub enum Offer {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    Desktop(stable::Release),
    #[cfg(not(target_os = "macos"))]
    Engine(bool),
}
pub struct Check {
    pub message: String,
    pub offer: Option<Offer>,
}

fn cli(dev: bool, check: bool) -> Result<String> {
    let mut cmd = Command::new(crate::terminal::resolve_sibling_oxe());
    cmd.args(["update", "--channel", if dev { "dev" } else { "stable" }]);
    if check {
        cmd.arg("--check");
    }
    let out = cmd.output()?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned().into());
    }
    Ok(String::from_utf8(out.stdout)?.trim().to_owned())
}

pub fn check(dev: bool) -> Result<Check> {
    #[cfg(target_os = "macos")]
    if !dev {
        return mac::check();
    }
    #[cfg(target_os = "linux")]
    if let Some(prefix) = linux::prefix()? {
        if dev || !update_path::linux_arcade::writable(&prefix) {
            return Ok(Check {
                message: if dev {
                    format!(
                        "Linux Arcade bundle updates are available on Stable only. {}",
                        update_path::BUNDLE_GUIDANCE
                    )
                } else {
                    update_path::BUNDLE_GUIDANCE.into()
                },
                offer: None,
            });
        }
        return linux::check(&prefix);
    }
    let message = cli(dev, true)?;
    #[cfg(target_os = "macos")]
    return Ok(Check {
        message: format!("Engine · {message}. Signed Arcade DMGs are available on Stable only."),
        offer: None,
    });
    #[cfg(not(target_os = "macos"))]
    Ok(Check {
        offer: message
            .contains("update available")
            .then_some(Offer::Engine(dev)),
        message,
    })
}

pub fn install(offer: Offer) -> Result<String> {
    match offer {
        #[cfg(target_os = "macos")]
        Offer::Desktop(release) => mac::install(release),
        #[cfg(target_os = "linux")]
        Offer::Desktop(release) => linux::install(release),
        #[cfg(not(target_os = "macos"))]
        Offer::Engine(dev) => cli(dev, false),
    }
}

#[cfg(any(target_os = "macos", target_os = "linux", test))]
mod stable {
    #[cfg(target_os = "linux")]
    use super::update_path::linux_arcade::Version;
    use super::*;
    #[cfg(not(target_os = "linux"))]
    use semver::Version;
    use serde_json::Value;
    #[cfg(any(target_os = "macos", test))]
    use sha2::{Digest, Sha256};
    use std::{io::Read, time::Duration};

    #[derive(Clone)]
    pub struct Release {
        pub version: Version,
    }
    impl Release {
        #[cfg(any(target_os = "macos", test))]
        pub fn image(&self) -> String {
            format!("OXE-Arcade-v{}-darwin-aarch64.dmg", self.version)
        }
        #[cfg(target_os = "linux")]
        pub fn archive(&self) -> String {
            update_path::linux_arcade::archive(self.version)
        }
        pub fn url(&self, name: &str) -> String {
            format!(
                "https://github.com/oxstack/oxe/releases/download/v{}/{name}",
                self.version
            )
        }
    }
    fn release(row: &Value, asset: fn(&Release) -> String) -> Option<Release> {
        if row["draft"] != false || row["prerelease"] != false {
            return None;
        }
        let version = Version::parse(row["tag_name"].as_str()?.strip_prefix('v')?).ok()?;
        #[cfg(not(target_os = "linux"))]
        if !version.pre.is_empty() || !version.build.is_empty() {
            return None;
        }
        let release = Release { version };
        let assets = row["assets"].as_array()?;
        for name in [&asset(&release)[..], "SHA256SUMS"] {
            let mut matches = assets.iter().filter(|a| a["name"] == name);
            if matches.next()?["browser_download_url"] != release.url(name)
                || matches.next().is_some()
            {
                return None;
            }
        }
        Some(release)
    }
    pub fn latest(rows: &[Value], asset: fn(&Release) -> String) -> Option<Release> {
        rows.iter()
            .filter_map(|row| release(row, asset))
            .max_by(|a, b| a.version.cmp(&b.version))
    }
    #[cfg(any(target_os = "macos", test))]
    pub fn verify(mut input: impl Read, manifest: &str, name: &str) -> Result<()> {
        let mut hashes = manifest.lines().filter_map(|line| {
            let (hash, file) = line.split_once("  ").or_else(|| line.split_once(" *"))?;
            (file == name).then_some(hash)
        });
        let expected = hashes.next().ok_or("Missing image digest")?;
        if hashes.next().is_some()
            || expected.len() != 64
            || !expected.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err("Invalid or ambiguous image digest".into());
        }
        let mut sha = Sha256::new();
        std::io::copy(&mut input, &mut sha)?;
        if !format!("{:x}", sha.finalize()).eq_ignore_ascii_case(expected) {
            return Err("DMG SHA-256 mismatch".into());
        }
        Ok(())
    }

    pub fn download(url: &str, mut dest: impl std::io::Write, limit: u64) -> Result<()> {
        let http: ureq::Agent = ureq::Agent::config_builder()
            .max_redirects(0)
            .timeout_global(Some(Duration::from_secs(180)))
            .build()
            .into();
        let get = |url: &str| http.get(url).header("User-Agent", "oxe-arcade").call();
        let mut response = get(url)?;
        if response.status().is_redirection() {
            let location = response
                .headers()
                .get("location")
                .ok_or("Missing download location")?
                .to_str()?;
            if !location.starts_with("https://release-assets.githubusercontent.com/") {
                return Err("Untrusted release redirect".into());
            }
            response = get(location)?;
        }
        if response.status() != 200 {
            return Err("Unexpected release response".into());
        }
        let mut reader = response.body_mut().as_reader().take(limit + 1);
        if std::io::copy(&mut reader, &mut dest)? > limit {
            return Err("Release download too large".into());
        }
        Ok(())
    }
    pub fn releases() -> Result<Vec<Value>> {
        let mut buf = Vec::new();
        download(
            "https://api.github.com/repos/oxstack/oxe/releases?per_page=100",
            &mut buf,
            8 << 20,
        )?;
        Ok(serde_json::from_slice(&buf)?)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use serde_json::json;
        #[test]
        fn precedence() {
            let versions = [
                "0.8.0-dev.5",
                "0.8.0-dev.10",
                "0.8.0",
                "0.8.1-dev.1",
                "0.8.1",
            ]
            .map(|s| semver::Version::parse(s).unwrap());
            assert!(
                versions
                    .windows(2)
                    .all(|w| w[0].cmp_precedence(&w[1]).is_lt())
            );
        }
        #[test]
        fn exact_assets_only_with_dmg_alias() {
            let release = Release {
                version: Version::parse("0.8.1").unwrap(),
            };
            let assets = [
                release.image(),
                "SHA256SUMS".into(),
                "OXE-Arcade-darwin-aarch64.dmg".into(),
            ]
            .map(|name| json!({"name":name,"browser_download_url":release.url(&name)}));
            let good =
                json!({"tag_name":"v0.8.1","draft":false,"prerelease":false,"assets":assets});
            assert_eq!(
                latest(std::slice::from_ref(&good), Release::image)
                    .unwrap()
                    .version,
                release.version
            );
            for url in [
                "http://github.com/oxstack/oxe/releases/download/v0.8.1/SHA256SUMS",
                "https://github.com.evil/oxstack/oxe/releases/download/v0.8.1/SHA256SUMS",
                "https://github.com/oxstack/oxe/releases/download/v0.8.1/SHA256SUMS?redirect",
            ] {
                let mut bad = good.clone();
                bad["assets"][1]["browser_download_url"] = json!(url);
                assert!(latest(&[bad], Release::image).is_none());
            }
            let mut bad = good.clone();
            bad["prerelease"] = json!(true);
            let mut missing = good;
            missing["assets"][0] = Value::Null;
            assert!(latest(&[bad, missing], Release::image).is_none());
        }
        #[cfg(target_os = "linux")]
        #[test]
        fn exact_linux_assets_only() {
            let release = Release {
                version: Version::parse("0.10.0").unwrap(),
            };
            let mut assets = vec![
                release.archive(),
                "SHA256SUMS".into(),
                "oxe-arcade-linux-aarch64.tar.gz".into(),
            ]
            .into_iter()
            .map(|name| json!({"name": name, "browser_download_url": release.url(&name)}))
            .collect::<Vec<_>>();
            let row = |assets: &[Value]| json!({"tag_name":"v0.10.0","draft":false,"prerelease":false,"assets":assets});
            assert_eq!(
                latest(&[row(&assets)], Release::archive).unwrap().version,
                release.version
            );
            assets.push(assets[0].clone());
            assert!(latest(&[row(&assets)], Release::archive).is_none());
            assets.pop();
            assets[0]["browser_download_url"] =
                json!(release.url("oxe-arcade-linux-aarch64.tar.gz"));
            assert!(latest(&[row(&assets)], Release::archive).is_none());
        }
        #[test]
        fn exact_digest() {
            let line =
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  image.dmg";
            assert!(verify(&b"abc"[..], line, "image.dmg").is_ok());
            assert!(verify(&b"abcd"[..], line, "image.dmg").is_err());
            for bad in [
                format!("{line}.bak"),
                format!("{line}\n{line}"),
                "abc  image.dmg".into(),
            ] {
                assert!(verify(&b"abc"[..], &bad, "image.dmg").is_err());
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::{stable, update_path::linux_arcade as bundle, *};
    use std::{
        fs::File,
        path::{Path, PathBuf},
    };

    pub fn prefix() -> Result<Option<PathBuf>> {
        let exe = std::env::current_exe()?;
        if exe.file_name().is_some_and(|name| name == "oxe-arcade")
            && let Some(prefix) = bundle::prefix(&exe)
        {
            return Ok(Some(prefix.to_owned()));
        }
        // A separately launched app can find a packaged engine on PATH.
        Ok(crate::terminal::resolve_sibling_oxe()
            .canonicalize()
            .ok()
            .filter(|exe| update_path::linux_arcade_cli(exe))
            .and_then(|exe| bundle::prefix(&exe).map(Path::to_owned)))
    }

    pub fn check(prefix: &Path) -> Result<Check> {
        if std::env::consts::ARCH != "aarch64" {
            return Err("Linux Arcade bundle updates require ARM64".into());
        }
        let current = bundle::installed(prefix)?;
        if let Some(release) = stable::latest(&stable::releases()?, stable::Release::archive)
            && release.version > current
        {
            return Ok(Check {
                message: format!("OXE Arcade {} available", release.version),
                offer: Some(Offer::Desktop(release)),
            });
        }
        Ok(Check {
            message: format!("No newer stable Linux bundle found · Arcade {current}"),
            offer: None,
        })
    }

    pub fn install(release: stable::Release) -> Result<String> {
        let prefix = prefix()?.ok_or("Missing Arcade install prefix")?;
        let _lock = update_path::lock(&prefix)?;
        if channel()? || !bundle::writable(&prefix) {
            return Err(update_path::BUNDLE_GUIDANCE.into());
        }
        if release.version <= bundle::installed(&prefix)? {
            return Ok(
                "Arcade is up to date. Restart Arcade to load the installed version.".into(),
            );
        }
        let staged = bundle::stage(&prefix, release.version, |name, dir| {
            stable::download(
                &release.url(name),
                File::create(dir.join(name))?,
                if name.ends_with(".tar.gz") {
                    512 << 20
                } else {
                    4 << 20
                },
            )
        })?;
        staged.install(&prefix, release.version)?;
        Ok(format!(
            "Installed OXE Arcade {}. Restart Arcade to use it.",
            release.version
        ))
    }
}

#[cfg(target_os = "macos")]
mod mac {
    use super::{stable::*, *};
    use rustix::fs::{CWD, RenameFlags, renameat_with};
    use semver::Version;
    use std::{
        fs::{self, File},
        path::Path,
        time::Duration,
    };

    const APP: &str = "OXE Arcade.app";
    pub fn check() -> Result<Check> {
        let releases = releases()?;
        let current =
            Version::parse(option_env!("OX_BUILD_VERSION").unwrap_or(env!("CARGO_PKG_VERSION")))?;
        if let Some(r) = latest(&releases, Release::image)
            && r.version.cmp_precedence(&current).is_gt()
        {
            if let Err(e) = install_target() {
                return Ok(Check {
                    message: format!("OXE Arcade {} available. {e}", r.version),
                    offer: None,
                });
            }
            return Ok(Check {
                message: format!("OXE Arcade {} available", r.version),
                offer: Some(Offer::Desktop(r)),
            });
        }
        Ok(Check {
            message: format!("No newer stable DMG found · Arcade {current}"),
            offer: None,
        })
    }

    fn run(cmd: &mut Command) -> Result<std::process::Output> {
        let out = cmd.output()?;
        if !out.status.success() {
            return Err(format!(
                "{} failed: {}",
                cmd.get_program().to_string_lossy(),
                String::from_utf8_lossy(&out.stderr)
            )
            .into());
        }
        Ok(out)
    }
    fn identity(app: &Path) -> Result<String> {
        if !app.symlink_metadata()?.is_dir() {
            return Err("Expected a real application directory".into());
        }
        run(Command::new("/usr/bin/codesign")
            .args(["--verify", "--deep", "--strict", "--check-notarization"])
            .arg(app))?;
        let info = String::from_utf8(
            run(Command::new("/usr/bin/codesign").arg("-dvvv").arg(app))?.stderr,
        )?;
        if !info
            .lines()
            .any(|l| l == "Identifier=eu.oxstack.oxe.arcade")
            || !info
                .lines()
                .any(|l| l.starts_with("Authority=Developer ID Application: "))
        {
            return Err("Expected Developer ID Application signature for OXE Arcade".into());
        }
        Ok(info
            .lines()
            .find_map(|l| l.strip_prefix("TeamIdentifier="))
            .filter(|s| s.len() == 10 && s.bytes().all(|c| c.is_ascii_alphanumeric()))
            .ok_or("Missing Apple team")?
            .to_owned())
    }
    fn verify_bundle(path: &Path, team: &str, r: &Release) -> Result<()> {
        if identity(path)? != team {
            return Err("Signing team changed".into());
        }
        let version = run(Command::new("/usr/bin/plutil")
            .args(["-extract", "OXEVersion", "raw"])
            .arg(path.join("Contents/Info.plist")))?;
        if String::from_utf8(version.stdout)?.trim() != r.version.to_string() {
            return Err("Bundle version mismatch".into());
        }
        Ok(())
    }
    fn exchange(a: &Path, b: &Path) -> Result<()> {
        renameat_with(CWD, a, CWD, b, RenameFlags::EXCHANGE)?;
        Ok(())
    }
    fn install_target() -> Result<std::path::PathBuf> {
        let exe = std::env::current_exe()?;
        if !exe.ends_with("OXE Arcade.app/Contents/MacOS/OXE Arcade") || exe.starts_with("/Volumes")
        {
            return Err("Install OXE Arcade in Applications first.".into());
        }
        let app = exe.ancestors().nth(3).ok_or("Missing app bundle")?;
        let parent = app.parent().ok_or("Missing install directory")?;
        use rustix::fs::{Access, access};
        access(parent, Access::WRITE_OK | Access::EXEC_OK)
            .map_err(|_| "Arcade needs a writable install directory to update.")?;
        access(app, Access::WRITE_OK)
            .map_err(|_| "Arcade needs a writable app bundle to update.")?;
        Ok(app.to_owned())
    }

    pub fn install(r: Release) -> Result<String> {
        let target = install_target()?;
        let app = target.as_path();
        let team = identity(app)?;
        let work = tempfile::tempdir()?;
        let image = r.image();
        let dmg = work.path().join(&image);
        let sums = work.path().join("SHA256SUMS");
        download(&r.url("SHA256SUMS"), File::create(&sums)?, 1 << 20)?;
        download(&r.url(&image), File::create(&dmg)?, 512 << 20)?;
        verify(File::open(&dmg)?, &fs::read_to_string(sums)?, &image)?;

        let stage = tempfile::Builder::new()
            .prefix(".oxe-")
            .tempdir_in(app.parent().ok_or("Missing install directory")?)?;
        let new = stage.path().join("OXE Arcade.new.app");
        let mount = tempfile::tempdir()?;
        run(Command::new("/usr/bin/hdiutil")
            .args(["attach", "-nobrowse", "-readonly", "-mountpoint"])
            .arg(mount.path())
            .arg(&dmg))?;
        let source = mount.path().join(APP);
        let copied = verify_bundle(&source, &team, &r)
            .and_then(|_| run(Command::new("/usr/bin/ditto").arg(&source).arg(&new)));
        if let Err(e) = run(Command::new("/usr/bin/hdiutil")
            .arg("detach")
            .arg(mount.path()))
        {
            let _ = mount.keep();
            return Err(e);
        }
        copied?;
        verify_bundle(&new, &team, &r)?;
        replace(
            app,
            stage,
            &r.version.to_string(),
            Duration::from_secs(30),
            || run(Command::new("/usr/bin/open").arg("-n").arg(app)).map(|_| ()),
        )
    }

    // Keep the current GUI alive as supervisor until the replacement has
    // processed a frame. Launch the executable directly to track its real PID.
    fn replace(
        app: &Path,
        stage: tempfile::TempDir,
        version: &str,
        timeout: Duration,
        relaunch: impl FnOnce() -> Result<()>,
    ) -> Result<String> {
        let backup = stage.path().join("OXE Arcade.new.app");
        let marker = stage.path().join("ready");
        exchange(app, &backup)?;
        let startup = Command::new(app.join("Contents/MacOS/OXE Arcade"))
            .env("OXE_ARCADE_UPDATE_READY_FILE", &marker)
            .spawn()
            .and_then(|mut child| {
                let expected = format!("{version} {}", child.id());
                let start = std::time::Instant::now();
                while start.elapsed() < timeout {
                    let ready = fs::read_to_string(&marker).is_ok_and(|s| s == expected);
                    match child.try_wait() {
                        Ok(Some(_)) => return Ok(false),
                        Ok(None) if ready => return Ok(true),
                        Ok(None) => std::thread::sleep(Duration::from_millis(50)),
                        Err(_) => break,
                    }
                }
                child.kill()?;
                child.wait()?;
                Ok(false)
            });
        if matches!(startup, Ok(true)) {
            return Ok("Restarting Arcade…".into());
        }
        if let Err(err) = exchange(app, &backup) {
            return Err(format!(
                "Rollback failed ({err}). Previous app saved in {}",
                stage.keep().display()
            )
            .into());
        }
        relaunch()?;
        Ok("Startup failed. Restored previous Arcade.".into())
    }

    #[test]
    fn replacement_requires_healthy_startup() {
        use std::os::unix::fs::PermissionsExt;
        for (script, healthy) in [
            (
                r#"printf '1.2.3 %s' "$$" > "$OXE_ARCADE_UPDATE_READY_FILE"; exec /bin/sleep 1"#,
                true,
            ),
            ("exit 0", false),
            (
                r#"echo wrong > "$OXE_ARCADE_UPDATE_READY_FILE"; exec /bin/sleep 5"#,
                false,
            ),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let app = dir.path().join(APP);
            fs::create_dir(&app).unwrap();
            fs::write(app.join("original"), "old").unwrap();
            let stage = tempfile::tempdir_in(dir.path()).unwrap();
            let path = stage.path().to_owned();
            let exe = path.join("OXE Arcade.new.app/Contents/MacOS/OXE Arcade");
            fs::create_dir_all(exe.parent().unwrap()).unwrap();
            fs::write(&exe, format!("#!/bin/sh\n{script}\n")).unwrap();
            fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
            let mut relaunched = false;
            replace(&app, stage, "1.2.3", Duration::from_millis(500), || {
                assert!(app.join("original").exists());
                relaunched = true;
                Ok(())
            })
            .unwrap();
            assert_eq!(relaunched, !healthy);
            assert_eq!(app.join("original").exists(), !healthy);
            assert!(!path.exists());
        }
    }
    #[test]
    fn swap_and_rollback() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join(APP);
        let b = dir.path().join("new.app");
        fs::create_dir(&a).unwrap();
        fs::create_dir(&b).unwrap();
        fs::write(a.join("original"), "old").unwrap();
        assert!(identity(&b).is_err());
        exchange(&a, &b).unwrap();
        assert!(b.join("original").exists());
        exchange(&a, &b).unwrap();
        assert!(a.join("original").exists());
    }
}

#[path = "../../../../../crates/oxe-cli/src/update_path.rs"]
mod update_path;

fn channel_file() -> Result<std::path::PathBuf> {
    Ok(update_path::read_path(
        update_path::channel_file()?,
        || {
            let exe = crate::terminal::resolve_sibling_oxe();
            if exe.is_absolute() {
                update_path::prefix(&exe.canonicalize()?)
            } else {
                std::env::home_dir()
                    .map(|home| home.join(".local"))
                    .ok_or_else(|| std::io::Error::other("Home directory unavailable"))
            }
        },
    )?)
}

pub fn channel() -> Result<bool> {
    read_channel(std::env::var("OXE_UPDATE_CHANNEL"), channel_file)
}

fn read_channel(
    override_value: std::result::Result<String, std::env::VarError>,
    path: impl FnOnce() -> Result<std::path::PathBuf>,
) -> Result<bool> {
    let value = match override_value {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) => {
            use std::io::Read;
            let mut value = String::new();
            match std::fs::File::open(path()?) {
                Ok(file) => {
                    file.take(32).read_to_string(&mut value)?;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
                Err(e) => return Err(e.into()),
            }
            if value.len() == 32 {
                return Err("Invalid saved release channel".into());
            }
            value.trim().to_owned()
        }
        Err(e) => return Err(e.into()),
    };
    match value.as_str() {
        "stable" => Ok(false),
        "dev" => Ok(true),
        _ => Err("Expected stable or dev as the release channel".into()),
    }
}

pub fn save_channel(dev: bool) -> Result<()> {
    if std::env::var_os("OXE_UPDATE_CHANNEL").is_some() {
        return Err("The release channel is set by OXE_UPDATE_CHANNEL.".into());
    }
    Ok(update_path::write_channel(
        &update_path::channel_file()?,
        dev,
    )?)
}

#[test]
fn channel_follows_cli_changes() {
    let home = tempfile::tempdir().unwrap();
    let path = home.path().join(".config/oxe/update-channel");
    let saved = || read_channel(Err(std::env::VarError::NotPresent), || Ok(path.clone())).unwrap();
    assert!(!saved());
    update_path::write_channel(&path, true).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "dev\n");
    std::fs::write(&path, "stable\n").unwrap();
    assert!(!saved());
    assert!(read_channel(Ok("dev".into()), || unreachable!()).unwrap());
}
