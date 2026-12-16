//! Shared by the CLI updater and Arcade (separate Cargo workspaces).
use std::{
    io,
    path::{Path, PathBuf},
};

pub const CHANNEL_FILE: &str = "lib/oxe/update-channel";

pub fn prefix(exe: &Path) -> io::Result<PathBuf> {
    let dir = exe
        .parent()
        .ok_or_else(|| io::Error::other("no executable directory"))?;
    // A signed bundle is replaced as a whole. Keep its channel in the
    // per-user install prefix, also used by install.sh and ~/.local/bin/oxe.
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
