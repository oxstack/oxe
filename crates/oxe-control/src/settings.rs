//! Preferences shared by oxe and the native desktop.
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const THEMES: &[usize] = if cfg!(target_os = "linux") {
    &[0, 1, 2, 3, 4]
} else {
    &[0, 1, 2, 3]
};
pub const TERMINALS: &[usize] = if cfg!(target_os = "macos") {
    &[0, 1, 2, 3, 4]
} else {
    &[0, 2, 3, 4]
};

pub fn index_help() -> String {
    format!("Theme indices {THEMES:?}. Terminal indices {TERMINALS:?}.")
}

#[test]
fn platform_indices() {
    assert_eq!(THEMES.contains(&4), cfg!(target_os = "linux"));
    assert_eq!(TERMINALS.contains(&1), cfg!(target_os = "macos"));
    assert!(!THEMES.contains(&5) && !TERMINALS.contains(&5));
    assert!(index_help().contains(&format!("{TERMINALS:?}")));
}

pub fn config() -> PathBuf {
    std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .unwrap_or_else(|| std::env::home_dir().unwrap_or_default().join(".config"))
        .join("oxe/arcade.json")
}
pub fn load() -> std::io::Result<Settings> {
    read(&config())
}

pub fn read(path: &std::path::Path) -> std::io::Result<Settings> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(serde_json::from_slice(&bytes)?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Settings::default()),
        Err(e) => Err(e),
    }
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub theme: usize,
    pub terminal: usize,
    pub endpoint: String,
    #[serde(skip)]
    pub dev: bool,
    pub auto_check: bool,
    #[serde(default = "default_true")]
    pub multi_stream: bool,
    #[serde(default)]
    pub online_distill: Option<bool>,
    #[serde(default)]
    pub latin_vocab_only: bool,
    pub login_hint_dismissed: bool,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            theme: 0,
            terminal: 0,
            endpoint: "http://127.0.0.1:8090".into(),
            dev: false,
            auto_check: true,
            multi_stream: default_true(),
            online_distill: None,
            latin_vocab_only: false,
            login_hint_dismissed: false,
        }
    }
}

impl Settings {
    pub fn online_distill_override(&self, configured: Option<&str>) -> Option<&'static str> {
        configured.is_none().then_some(match self.online_distill {
            None => "auto",
            Some(true) => "1",
            Some(false) => "0",
        })
    }

    /// Override to pass to the local server. Explicit launch options win
    /// over the preference. None leaves the engine default or existing option intact.
    pub fn quantum_override(&self, flag: Option<u64>, configured: Option<&str>) -> Option<u64> {
        flag.or_else(|| (!self.multi_stream && configured.is_none()).then_some(0))
    }

    /// Remote Arcade connections must never silently redirect local CLI clients.
    pub fn local_endpoint(&self) -> String {
        crate::launch::endpoint(&self.endpoint)
            .map(|addr| format!("http://{addr}"))
            .unwrap_or_else(|_| Self::default().endpoint)
    }
}

#[test]
fn latin_vocab_is_opt_in() {
    assert!(!Settings::default().latin_vocab_only);
    let old: Settings = serde_json::from_str(r#"{"online_distill":true}"#).unwrap();
    assert!(!old.latin_vocab_only);
    assert_eq!(old.online_distill, Some(true));
}

#[test]
fn local_defaults_and_automatic_checks() {
    let settings = Settings {
        endpoint: "https://example.invalid".into(),
        ..Default::default()
    };
    assert_eq!(settings.local_endpoint(), "http://127.0.0.1:8090");
    let settings = Settings::default();
    assert!(settings.auto_check && settings.multi_stream && !settings.dev);
    assert_eq!(
        crate::launch::endpoint(&settings.endpoint).unwrap().port(),
        8090
    );
}

/// Only the two managed paths (including E19's original location).
/// Never follow a symlink into a different directory or remove a supplied pack.
pub fn reset_drafter() -> std::io::Result<usize> {
    let root = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::home_dir().map(|h| h.join(".cache")))
        .ok_or_else(|| std::io::Error::other("No cache directory"))?;
    clear_drafters(&root)
}
fn clear_drafters(root: &std::path::Path) -> std::io::Result<usize> {
    let mut count = 0;
    for (dir, file) in [
        ("nemo", "drafter.oxvd01"),
        ("vdraft", "qwen4-35b-a3b.oxvd01"),
    ] {
        let base = root.join("oxe");
        let sub = base.join(dir);
        let path = sub.join(file);
        if !path.try_exists()? {
            continue;
        }
        if !base.symlink_metadata()?.is_dir()
            || !sub.symlink_metadata()?.is_dir()
            || !path.symlink_metadata()?.is_file()
        {
            return Err(std::io::Error::other(
                "Refusing to reset a linked drafter cache",
            ));
        }
        std::fs::remove_file(path)?;
        count += 1;
    }
    Ok(count)
}

#[test]
fn reset_only_managed_packs() {
    let root = tempfile::tempdir().unwrap();
    for name in [
        "nemo/drafter.oxvd01",
        "vdraft/qwen4-35b-a3b.oxvd01",
        "vdraft/base.oxvd01",
    ] {
        let p = root.path().join("oxe").join(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, []).unwrap();
    }
    assert_eq!(clear_drafters(root.path()).unwrap(), 2);
    assert_eq!(clear_drafters(root.path()).unwrap(), 0);
    assert!(root.path().join("oxe/vdraft/base.oxvd01").exists());
}

#[test]
fn legacy_booleans_and_auto_respect_explicit_modes() {
    for (json, mode) in [
        (r#"{}"#, "auto"),
        (r#"{"online_distill":false}"#, "0"),
        (r#"{"online_distill":true}"#, "1"),
    ] {
        let s: Settings = serde_json::from_str(json).unwrap();
        assert_eq!(s.online_distill_override(None), Some(mode));
        for explicit in ["0", "1"] {
            assert_eq!(s.online_distill_override(Some(explicit)), None);
        }
    }
}

#[test]
fn arcade_json_round_trip_preserves_legacy_keys() {
    let legacy = serde_json::json!({
        "theme":2,"terminal":3,"endpoint":"http://127.0.0.1:8091",
        "auto_check":false,"multi_stream":false,"online_distill":null,
        "latin_vocab_only":true,"login_hint_dismissed":true
    });
    let settings: Settings = serde_json::from_value(legacy.clone()).unwrap();
    assert_eq!(serde_json::to_value(settings).unwrap(), legacy);
}

/// Keep the calibration file distinct from Arcade preferences and the
/// model registry. The engine supplies the schema through its FromStr.
pub fn read_calibration<T>(path: &std::path::Path) -> std::io::Result<T>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    use std::io::{Error, ErrorKind, Read};
    let mut body = String::new();
    std::fs::File::open(path)?
        .take(4097)
        .read_to_string(&mut body)?;
    if body.len() > 4096 {
        return Err(Error::new(ErrorKind::InvalidData, "oxe.toml exceeds 4 KiB"));
    }
    body.parse::<T>()
        .map_err(|e| Error::new(ErrorKind::InvalidData, e.to_string()))
}

/// Check that the generated TOML round-trips before replacing a previous result.
pub fn write_calibration<T>(path: &std::path::Path, config: &T) -> std::io::Result<()>
where
    T: std::fmt::Display + std::str::FromStr + PartialEq,
    T::Err: std::fmt::Display,
{
    use std::io::{Error, ErrorKind, Write};
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(std::path::Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    write!(tmp, "{config}")?;
    tmp.as_file().sync_all()?;
    if read_calibration::<T>(tmp.path())? != *config {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "calibration did not round-trip",
        ));
    }
    tmp.persist(path)?;
    std::fs::File::open(dir)?.sync_all()
}

#[test]
fn write_relative_calibration() {
    // Reserve a unique bare name without changing the process working directory.
    let file = tempfile::Builder::new()
        .suffix("-plan.json")
        .tempfile_in(".")
        .unwrap();
    let path = std::path::Path::new(file.path().file_name().unwrap());
    write_calibration(path, &42u32).unwrap();
    assert_eq!(read_calibration::<u32>(path).unwrap(), 42);
}
