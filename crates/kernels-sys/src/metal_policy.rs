/// Automatic selection permits eligible graphs. Only explicit enablement
/// forces individual projections outside the normal prefill schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Auto,
    On,
    Off,
}

pub(crate) fn mode(value: Option<&std::ffi::OsStr>) -> Mode {
    let Some(value) = value else {
        return Mode::Auto;
    };
    let Some(value) = value.to_str() else {
        return Mode::Off;
    };
    match value
        .trim_matches(|c: char| c.is_ascii_whitespace() || c == '\x0b')
        .to_ascii_lowercase()
        .as_str()
    {
        "" | "auto" => Mode::Auto,
        "on" | "1" | "true" => Mode::On,
        _ => Mode::Off,
    }
}

pub fn enabled(value: Option<&std::ffi::OsStr>) -> bool {
    mode(value) != Mode::Off
}

#[test]
fn automatic_metal_permits_graphs_without_forcing_projections() {
    use std::ffi::OsStr;
    assert_eq!(mode(None), Mode::Auto);
    for raw in ["auto", " AUTO ", "\x0bauto\x0b", ""] {
        assert_eq!(mode(Some(OsStr::new(raw))), Mode::Auto);
    }
    for raw in ["on", "1", "true", " On "] {
        assert_eq!(mode(Some(OsStr::new(raw))), Mode::On);
    }
    for raw in ["off", "0", "false", "sme", "unknown"] {
        assert!(!enabled(Some(OsStr::new(raw))));
    }
}
