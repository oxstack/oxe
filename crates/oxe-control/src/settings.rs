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
    pub online_distill: bool,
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
            online_distill: false,
            login_hint_dismissed: false,
        }
    }
}

impl Settings {
    pub fn online_distill_override(&self, configured: Option<&str>) -> Option<&'static str> {
        (self.online_distill && configured.is_none()).then_some("1")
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
