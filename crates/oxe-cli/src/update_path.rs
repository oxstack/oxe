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
