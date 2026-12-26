//! Shared by the CLI updater and Arcade (separate Cargo workspaces).
use std::{
    io,
    path::{Path, PathBuf},
};

pub fn channel_file() -> io::Result<PathBuf> {
    std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::home_dir().map(|home| home.join(".config")))
        .map(|dir| dir.join("oxe/update-channel"))
        .ok_or_else(|| io::Error::other("missing configuration directory"))
}

pub fn read_path(
    user: PathBuf,
    prefix: impl FnOnce() -> io::Result<PathBuf>,
) -> io::Result<PathBuf> {
    if user.try_exists()? {
        Ok(user)
    } else {
        Ok(prefix()?.join("lib/oxe/update-channel"))
    }
}

pub fn write_channel(path: &Path, dev: bool) -> io::Result<()> {
    use std::io::Write;
    let dir = path
        .parent()
        .ok_or_else(|| io::Error::other("missing update directory"))?;
    if path.is_symlink() || dir.is_symlink() || dir.parent().is_some_and(|d| d.is_symlink()) {
        return Err(io::Error::other(
            "Cannot save the release channel through a symbolic link.",
        ));
    }
    std::fs::create_dir_all(dir)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    writeln!(file, "{}", if dev { "dev" } else { "stable" })?;
    file.persist(path)?;
    Ok(())
}

#[cfg(target_os = "linux")]
pub fn lock(prefix: &Path) -> io::Result<std::fs::File> {
    let lock = std::fs::File::open(prefix)?;
    lock.try_lock()
        .map_err(|e| io::Error::other(format!("cannot lock install prefix: {e}")))?;
    Ok(lock)
}

#[test]
fn user_choice_supersedes_legacy_channel() {
    let tmp = tempfile::tempdir().unwrap();
    let legacy = tmp.path().join("lib/oxe/update-channel");
    let user = tmp.path().join(".config/oxe/update-channel");
    write_channel(&legacy, true).unwrap();
    let saved = || read_path(user.clone(), || Ok(tmp.path().to_owned())).unwrap();
    assert_eq!(saved(), legacy);
    write_channel(&user, false).unwrap();
    assert_eq!(saved(), user);
    assert_eq!(std::fs::read_to_string(saved()).unwrap(), "stable\n");
    assert_eq!(std::fs::read_to_string(legacy).unwrap(), "dev\n");
}

pub fn prefix(exe: &Path) -> io::Result<PathBuf> {
    #[cfg(target_os = "linux")]
    if let Some(prefix) = linux_arcade::prefix(exe) {
        return Ok(prefix.to_owned());
    }
    let dir = exe
        .parent()
        .ok_or_else(|| io::Error::other("no executable directory"))?;
    // The legacy bundle preference lived under the per-user install prefix.
    if dir.ends_with("OXE Arcade.app/Contents/MacOS") {
        return std::env::home_dir()
            .map(|home| home.join(".local"))
            .ok_or_else(|| io::Error::other("missing home directory"));
    }
    // install.sh resolves bin/oxe to lib/oxe/vX.Y.Z/oxe.
    let versioned = dir.parent().is_some_and(|p| p.ends_with("lib/oxe"))
        && dir
            .file_name()
            .is_some_and(|n| n.as_encoded_bytes().starts_with(b"v"));
    dir.ancestors()
        .nth(if versioned { 3 } else { 1 })
        .map(Path::to_owned)
        .ok_or_else(|| io::Error::other("missing install prefix"))
}

#[test]
fn install_prefixes() {
    for path in ["/tmp/oxe/bin/oxe", "/tmp/oxe/lib/oxe/v0.8.0/oxe"] {
        assert_eq!(prefix(Path::new(path)).unwrap(), Path::new("/tmp/oxe"));
    }
    assert_eq!(
        prefix(Path::new("/Applications/OXE Arcade.app/Contents/MacOS/oxe")).unwrap(),
        std::env::home_dir().unwrap().join(".local")
    );
}

#[cfg(target_os = "linux")]
pub const BUNDLE_GUIDANCE: &str = "This CLI is bundled with OXE Arcade. Update the full OXE Arcade bundle or use your system package manager.";

#[cfg(target_os = "linux")]
pub fn linux_arcade_cli(exe: &Path) -> bool {
    exe.ends_with("oxe-arcade/usr/bin/oxe")
}

#[cfg(target_os = "linux")]
pub mod linux_arcade {
    use std::ffi::{c_char, c_int, c_uint};
    use std::{
        ffi::CString,
        fmt,
        fs::{self, File, Metadata},
        io,
        os::unix::fs::{MetadataExt, PermissionsExt},
        path::Path,
        process::{Command, Stdio},
    };

    const BUNDLE: &str = "lib/oxe-arcade";
    const BIN: &str = "lib/oxe-arcade/usr/bin";
    const LAUNCHER_FILES: [(&str, u32); 4] = [
        ("bin/oxe-arcade", 0o755),
        ("share/applications/eu.oxstack.oxe-arcade.desktop", 0o644),
        (
            "share/icons/hicolor/scalable/apps/eu.oxstack.oxe-arcade.svg",
            0o644,
        ),
        (
            "share/icons/hicolor/512x512/apps/eu.oxstack.oxe-arcade.png",
            0o644,
        ),
    ];

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub struct Version([u64; 3]);

    impl Version {
        pub fn parse(value: &str) -> io::Result<Self> {
            let invalid = || io::Error::other("expected a stable Arcade version (X.Y.Z)");
            let mut parts = value.split('.');
            let mut version = [0; 3];
            for number in &mut version {
                let part = parts.next().ok_or_else(invalid)?;
                *number = part.parse().map_err(|_| invalid())?;
                if number.to_string() != part {
                    return Err(invalid());
                }
            }
            if parts.next().is_some() {
                return Err(invalid());
            }
            Ok(Self(version))
        }
    }

    impl fmt::Display for Version {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            let [major, minor, patch] = self.0;
            write!(f, "{major}.{minor}.{patch}")
        }
    }

    pub fn archive(version: Version) -> String {
        format!("oxe-arcade-v{version}-linux-aarch64.tar.gz")
    }

    pub fn prefix(exe: &Path) -> Option<&Path> {
        if !exe.parent()?.ends_with(BIN) {
            return None;
        }
        exe.ancestors().nth(5)
    }

    const AT_FDCWD: c_int = -100;
    const AT_EACCESS: c_int = 0x200;
    const RENAME_EXCHANGE: c_uint = 2;

    unsafe extern "C" {
        fn faccessat(dir: c_int, path: *const c_char, mode: c_int, flags: c_int) -> c_int;
        fn renameat2(
            old_dir: c_int,
            old_path: *const c_char,
            new_dir: c_int,
            new_path: *const c_char,
            flags: c_uint,
        ) -> c_int;
    }

    fn accessible(path: &Path, mode: c_int) -> bool {
        CString::new(path.as_os_str().as_encoded_bytes()).is_ok_and(|path| {
            // SAFETY: path is a live NUL-terminated string for the duration of the call.
            unsafe { faccessat(AT_FDCWD, path.as_ptr(), mode, AT_EACCESS) == 0 }
        })
    }

    pub fn writable(prefix: &Path) -> bool {
        let exe = prefix.join(BIN).join("oxe-arcade");
        exe.symlink_metadata().is_ok_and(|m| m.is_file())
            && exe.ancestors().skip(1).take(4).all(|p| p.symlink_metadata().is_ok_and(|m| m.is_dir()))
            && accessible(&exe, 3) // W_OK | X_OK
            && accessible(&prefix.join(BUNDLE), 3)
            && accessible(&prefix.join("lib"), 3)
    }

    fn version_output(bin: &Path, exe: &str) -> io::Result<String> {
        let out = Command::new(bin.join(exe)).arg("--version").output()?;
        if !out.status.success() {
            return Err(io::Error::other(format!("{exe} --version failed")));
        }
        String::from_utf8(out.stdout).map_err(io::Error::other)
    }

    pub fn installed(prefix: &Path) -> io::Result<Version> {
        let output = version_output(&prefix.join(BIN), "oxe-arcade")?;
        Version::parse(
            output
                .trim()
                .strip_prefix("OXE Arcade ")
                .unwrap_or_default(),
        )
    }

    fn sha256(path: &Path) -> io::Result<String> {
        let out = Command::new("sha256sum")
            .stdin(File::open(path)?)
            .output()?;
        let digest = std::str::from_utf8(&out.stdout)
            .ok()
            .and_then(|s| s.strip_suffix("  -\n"));
        match digest {
            Some(digest) if out.status.success() && valid_digest(digest) => Ok(digest.to_owned()),
            _ => Err(io::Error::other("sha256sum failed")),
        }
    }

    fn valid_digest(hash: &str) -> bool {
        hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit())
    }

    fn verify_checksum(archive: &Path, name: &str, manifest: &str) -> io::Result<()> {
        let mut entries = manifest.lines().filter_map(|line| {
            let (hash, file) = line.split_once("  ").or_else(|| line.split_once(" *"))?;
            (file == name).then_some(hash)
        });
        let hash = entries
            .next()
            .ok_or_else(|| io::Error::other("missing Arcade SHA256SUMS entry"))?;
        if !valid_digest(hash)
            || entries.next().is_some()
            || !sha256(archive)?.eq_ignore_ascii_case(hash)
        {
            return Err(io::Error::other(
                "Arcade SHA256SUMS mismatch or duplicate entry",
            ));
        }
        Ok(())
    }

    fn run_gh(cmd: &mut Command, failure: &str) -> io::Result<()> {
        match cmd.status() {
            Ok(status) if status.success() => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Err(io::Error::other(
                "gh unavailable. Install GitHub CLI for gh attestation verify, then retry the Arcade update.",
            )),
            Err(e) => Err(e),
            Ok(_) => Err(io::Error::other(failure)),
        }
    }

    pub struct Staged {
        work: tempfile::TempDir,
        root: std::path::PathBuf,
    }

    pub fn stage<E: From<io::Error>>(
        prefix: &Path,
        version: Version,
        mut download: impl FnMut(&str, &Path) -> Result<(), E>,
    ) -> Result<Staged, E> {
        run_gh(
            Command::new("gh").arg("--version").stdout(Stdio::null()),
            "cannot run GitHub CLI",
        )?;
        let work = tempfile::Builder::new()
            .prefix(".oxe-arcade-update-")
            .tempdir_in(prefix.join("lib").canonicalize()?)?;
        let asset = archive(version);
        let provenance = format!("oxe-v{version}.provenance.jsonl");
        let file = work.path().join(&asset);
        download("SHA256SUMS", work.path())?;
        download(&asset, work.path())?;
        verify_checksum(
            &file,
            &asset,
            &fs::read_to_string(work.path().join("SHA256SUMS"))?,
        )?;
        // Use the published attestation so an unattended update can verify it locally.
        download(&provenance, work.path())?;
        run_gh(
            Command::new("gh").current_dir(work.path()).args([
                "attestation",
                "verify",
                &asset,
                "--bundle",
                &provenance,
                "--repo",
                "oxstack/oxe",
                "--signer-workflow",
                "oxstack/oxe/.github/workflows/release.yml",
            ]),
            "Arcade attestation verification failed. Check the release provenance and retry.",
        )?;
        let unpack = work.path().join("unpack");
        fs::create_dir(&unpack)?;
        // Only extract the authenticated release, into a private empty directory.
        if !Command::new("tar")
            .env_remove("TAR_OPTIONS")
            .args([
                "--extract",
                "--gzip",
                "--no-same-owner",
                "--no-same-permissions",
                "--keep-old-files",
                "--file",
            ])
            .arg(&file)
            .arg("--directory")
            .arg(&unpack)
            .status()?
            .success()
        {
            return Err(io::Error::other("cannot extract Arcade release archive").into());
        }
        let root = unpack
            .join(asset.strip_suffix(".tar.gz").unwrap())
            .join("usr");
        validate(&unpack, &root, version)?;
        Ok(Staged { work, root })
    }

    fn directory_tree(root: &Path, dest: &Path, create: bool) -> io::Result<()> {
        if dest == root {
            return Ok(());
        }
        directory_tree(
            root,
            dest.parent()
                .ok_or_else(|| io::Error::other("missing Arcade parent"))?,
            create,
        )?;
        match dest.symlink_metadata() {
            Ok(meta) if meta.is_dir() => Ok(()),
            Err(e) if create && e.kind() == io::ErrorKind::NotFound => fs::create_dir(dest),
            Err(e) => Err(e),
            Ok(_) => Err(io::Error::other("expected a real Arcade directory")),
        }
    }

    fn validate(unpack: &Path, root: &Path, version: Version) -> io::Result<()> {
        for (rel, mode) in LAUNCHER_FILES {
            let file = root.join(rel);
            directory_tree(unpack, file.parent().unwrap(), false)?;
            if !file.symlink_metadata()?.is_file() {
                return Err(io::Error::other("invalid Arcade launcher or desktop asset"));
            }
            fs::set_permissions(file, fs::Permissions::from_mode(mode))?;
        }
        let bin = root.join(BIN);
        directory_tree(unpack, &bin, false)?;
        for exe in ["oxe-arcade", "oxe", "oxe-server"] {
            let meta = bin.join(exe).symlink_metadata()?;
            if !meta.is_file() || meta.mode() & 0o111 == 0 {
                return Err(io::Error::other(format!("invalid staged {exe}")));
            }
        }
        for (exe, name) in [
            ("oxe-arcade", "OXE Arcade"),
            ("oxe", "oxe"),
            ("oxe-server", "oxe-server"),
        ] {
            if version_output(&bin, exe)?.trim() != format!("{name} {version}") {
                return Err(io::Error::other(format!(
                    "staged {exe} --version mismatched"
                )));
            }
        }
        Ok(())
    }

    fn exchange(a: &Path, b: &Path) -> io::Result<()> {
        let a = CString::new(a.as_os_str().as_encoded_bytes())?;
        let b = CString::new(b.as_os_str().as_encoded_bytes())?;
        // SAFETY: both path pointers are NUL-terminated strings that outlive the call.
        if unsafe { renameat2(AT_FDCWD, a.as_ptr(), AT_FDCWD, b.as_ptr(), RENAME_EXCHANGE) } == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    impl Staged {
        pub fn install(self, prefix: &Path, version: Version) -> io::Result<()> {
            deduplicate(prefix, &self.root, version);
            let mut changed = Vec::new();
            let result = (|| -> io::Result<()> {
                for name in std::iter::once(BUNDLE).chain(LAUNCHER_FILES.map(|(name, _)| name)) {
                    let live = prefix.join(name);
                    let staged = self.root.join(name);
                    directory_tree(prefix, live.parent().unwrap(), true)?;
                    let existed = match live.symlink_metadata() {
                        Ok(m)
                            if (name == BUNDLE && m.is_dir())
                                || (name != BUNDLE && (m.is_file() || m.is_symlink())) =>
                        {
                            true
                        }
                        Err(e) if name != BUNDLE && e.kind() == io::ErrorKind::NotFound => false,
                        Err(e) => return Err(e),
                        Ok(_) => {
                            return Err(io::Error::other(format!(
                                "unexpected Arcade install entry {name}"
                            )));
                        }
                    };
                    if existed {
                        exchange(&staged, &live)?;
                    } else {
                        fs::rename(&staged, &live)?;
                    }
                    changed.push((staged, live, existed));
                }
                Ok(())
            })();
            if let Err(error) = result {
                let mut failures = Vec::new();
                for (staged, live, existed) in changed.into_iter().rev() {
                    let restore = if existed {
                        exchange(&staged, &live)
                    } else {
                        fs::rename(&live, &staged)
                    };
                    if let Err(e) = restore {
                        failures.push(e.to_string());
                    }
                }
                if !failures.is_empty() {
                    return Err(io::Error::other(format!(
                        "{error}. Arcade rollback failed ({}). Backup kept in {}",
                        failures.join(", "),
                        self.work.keep().display(),
                    )));
                }
                return Err(error);
            }
            Ok(())
        }
    }

    fn matching_files(a: &Metadata, b: &Metadata) -> bool {
        a.is_file()
            && b.is_file()
            && a.dev() == b.dev()
            && a.ino() != b.ino()
            && a.mode() == b.mode()
            && a.len() == b.len()
    }

    pub fn deduplicate(prefix: &Path, arcade: &Path, version: Version) {
        let cli = prefix.join(format!("lib/oxe/v{version}"));
        let arcade = arcade.join(BIN);
        if directory_tree(prefix, &cli, false).is_err() {
            return;
        }
        for exe in ["oxe", "oxe-server"] {
            let standalone = cli.join(exe);
            let bundled = arcade.join(exe);
            let link = || -> io::Result<()> {
                let original = bundled.symlink_metadata()?;
                if !matching_files(&standalone.symlink_metadata()?, &original) {
                    return Ok(());
                }
                let temp = tempfile::tempdir_in(&arcade)?;
                let linked = temp.path().join(exe);
                fs::hard_link(&standalone, &linked)?;
                // Verify the linked inode, since another installer may replace the source name.
                if !matching_files(&linked.symlink_metadata()?, &original)
                    || sha256(&linked)? != sha256(&bundled)?
                {
                    return Ok(());
                }
                let live = bundled.symlink_metadata()?;
                if live.dev() == original.dev() && live.ino() == original.ino() {
                    fs::rename(linked, bundled)?;
                }
                Ok(())
            };
            // Matching binaries still work as independent installs if linking fails.
            let _ = link();
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        const OLD: &str = "0.10.0";
        const NEW: &str = "0.10.1";

        fn executable(path: &Path, script: &str) {
            fs::write(path, format!("#!/bin/sh\n{script}\n")).unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
        }

        fn fixture(prefix: &Path, version: &str) {
            let bin = prefix.join(BIN);
            fs::create_dir_all(&bin).unwrap();
            for (exe, name) in [
                ("oxe-arcade", "OXE Arcade"),
                ("oxe", "oxe"),
                ("oxe-server", "oxe-server"),
            ] {
                executable(&bin.join(exe), &format!("echo '{name} {version}'"));
            }
            for (name, _) in LAUNCHER_FILES {
                let file = prefix.join(name);
                fs::create_dir_all(file.parent().unwrap()).unwrap();
                fs::write(file, version).unwrap();
            }
        }

        #[test]
        fn swaps_full_bundle_and_rolls_back_partial_launcher_refresh() {
            let tmp = tempfile::tempdir().unwrap();
            let prefix = tmp.path();
            fixture(prefix, OLD);
            let exe = prefix.join(BIN).join("oxe-arcade");
            assert_eq!(super::prefix(&exe), Some(prefix));
            assert!(writable(prefix));
            let version = Version::parse(NEW).unwrap();
            let staged = || {
                let work = tempfile::tempdir_in(prefix.join("lib")).unwrap();
                let root = work.path().join("usr");
                fixture(&root, NEW);
                validate(work.path(), &root, version).unwrap();
                Staged { work, root }
            };
            let missing = prefix.join(LAUNCHER_FILES[1].0);
            let blocker = prefix.join(LAUNCHER_FILES[3].0);
            fs::remove_file(&missing).unwrap();
            fs::remove_file(&blocker).unwrap();
            fs::create_dir(&blocker).unwrap();
            assert!(staged().install(prefix, version).is_err());
            assert_eq!(installed(prefix).unwrap(), Version::parse(OLD).unwrap());
            assert_eq!(
                fs::read_to_string(prefix.join(LAUNCHER_FILES[0].0)).unwrap(),
                OLD
            );
            assert_eq!(
                fs::read_to_string(prefix.join(LAUNCHER_FILES[2].0)).unwrap(),
                OLD
            );
            assert!(!missing.exists());

            fs::remove_dir(blocker).unwrap();
            staged().install(prefix, version).unwrap();
            assert_eq!(installed(prefix).unwrap(), version);
            for (name, mode) in LAUNCHER_FILES {
                let file = prefix.join(name);
                assert_eq!(fs::read_to_string(&file).unwrap(), NEW);
                assert_eq!(file.metadata().unwrap().mode() & 0o777, mode);
            }
        }

        #[test]
        fn deduplicates_identical_binaries_without_coupling_future_replacements() {
            let tmp = tempfile::tempdir().unwrap();
            let prefix = tmp.path();
            fixture(prefix, NEW);
            let version = Version::parse(NEW).unwrap();
            let cli = prefix.join(format!("lib/oxe/v{version}"));
            fs::create_dir_all(&cli).unwrap();
            let cli_oxe = cli.join("oxe");
            let arcade = prefix.join(BIN);
            fs::copy(arcade.join("oxe"), &cli_oxe).unwrap();
            executable(&cli.join("oxe-server"), &format!("echo 'axe-server {NEW}'"));
            let inode = |path: &Path| path.metadata().unwrap().ino();
            deduplicate(prefix, prefix, version);
            assert_eq!(inode(&cli_oxe), inode(&arcade.join("oxe")));
            assert_ne!(
                inode(&cli.join("oxe-server")),
                inode(&arcade.join("oxe-server"))
            );
            let staged = cli.join("replacement");
            executable(&staged, "echo replaced");
            fs::rename(staged, &cli_oxe).unwrap();
            assert_eq!(version_output(&cli, "oxe").unwrap().trim(), "replaced");
            assert_eq!(
                version_output(&arcade, "oxe").unwrap().trim(),
                format!("oxe {NEW}")
            );
        }

        #[test]
        fn validates_all_versions_and_rejects_linked_bundle_files() {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("usr");
            let version = Version::parse(NEW).unwrap();
            fixture(&root, NEW);
            for exe in ["oxe-arcade", "oxe", "oxe-server"] {
                let path = root.join(BIN).join(exe);
                executable(&path, "echo 'wrong version'");
                let error = validate(tmp.path(), &root, version).unwrap_err();
                assert!(error.to_string().contains(exe));
                fixture(&root, NEW);
            }
            let path = root.join(BIN).join("oxe-arcade");
            fs::rename(&path, path.with_file_name("target")).unwrap();
            std::os::unix::fs::symlink("target", &path).unwrap();
            assert!(!writable(&root));
            assert!(validate(tmp.path(), &root, version).is_err());
        }

        #[test]
        fn archive_requires_checksum_and_release_workflow_attestation() {
            const TEST: &str = "TEST_ARCADE_ATTESTATION_DIR";
            let Some(tmp) = std::env::var_os(TEST) else {
                let tmp = tempfile::tempdir().unwrap();
                let search_path = std::env::join_paths(
                    std::iter::once(tmp.path().to_owned())
                        .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
                )
                .unwrap();
                let status = Command::new(std::env::current_exe().unwrap())
                    .arg("archive_requires_checksum_and_release_workflow_attestation")
                    .env(TEST, tmp.path())
                    .env("PATH", search_path)
                    .status()
                    .unwrap();
                assert!(status.success());
                return;
            };
            let tmp = Path::new(&tmp);
            let prefix = tmp.join("prefix");
            fixture(&prefix, OLD);
            let version = Version::parse(NEW).unwrap();
            let asset = archive(version);
            let stem = asset.strip_suffix(".tar.gz").unwrap();
            fixture(&tmp.join(stem).join("usr"), NEW);
            let tar = Command::new("tar")
                .current_dir(tmp)
                .args(["-czf", &asset, stem])
                .status()
                .unwrap();
            assert!(tar.success());
            let sums = tmp.join("SHA256SUMS");
            let provenance = format!("oxe-v{version}.provenance.jsonl");
            fs::write(tmp.join(&provenance), "fixture attestation").unwrap();
            let hash = sha256(&tmp.join(&asset)).unwrap();
            let entry = format!("{hash}  {asset}\n");

            let gh = tmp.join("gh");
            executable(&gh, "test \"$1\" = --version");
            let prepare = || {
                stage(&prefix, version, |name, dest| {
                    fs::copy(tmp.join(name), dest.join(name)).map(|_| ())
                })
            };
            fs::write(&sums, format!("{entry}{entry}")).unwrap();
            assert!(prepare().err().unwrap().to_string().contains("SHA256SUMS"));
            fs::write(&sums, &entry).unwrap();
            let error = prepare().err().unwrap().to_string();
            assert!(error.contains("attestation verification failed"));
            assert_eq!(installed(&prefix).unwrap(), Version::parse(OLD).unwrap());

            let verify = format!(
                "test \"$1\" = --version || test \"$*\" = 'attestation verify {asset} --bundle {provenance} --repo oxstack/oxe --signer-workflow oxstack/oxe/.github/workflows/release.yml'"
            );
            executable(&gh, &verify);
            prepare().unwrap().install(&prefix, version).unwrap();
            assert_eq!(installed(&prefix).unwrap(), version);
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn linux_bundle_is_not_a_standalone_install() {
    for path in [
        "/usr/lib/oxe-arcade/usr/bin/oxe",
        "/tmp/oxe-arcade/usr/bin/oxe",
    ] {
        assert!(linux_arcade_cli(Path::new(path)));
    }
    assert!(!linux_arcade_cli(Path::new("/usr/bin/oxe")));
    assert!(!linux_arcade_cli(Path::new(
        "/tmp/other-oxe-arcade/usr/bin/oxe"
    )));
}
