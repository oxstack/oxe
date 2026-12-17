//! Shared storage for CLI and desktop preferences. Service registrations and
//! the updater's channel have their own authoritative OS / installer state.
use oxe_control::settings::Settings;
use std::{fs, io, path::Path};

fn read(path: &Path) -> io::Result<Settings> {
    match fs::read(path) {
        Ok(bytes) => Ok(serde_json::from_slice(&bytes)?),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Settings::default()),
        Err(e) => Err(e),
    }
}
pub fn load() -> io::Result<Settings> {
    read(&oxe_control::settings::config())
}

pub fn save(previous: &Settings, next: &Settings) -> io::Result<()> {
    write(&oxe_control::settings::config(), previous, next)
}

fn write(path: &Path, previous: &Settings, next: &Settings) -> io::Result<()> {
    let dir = path
        .parent()
        .ok_or_else(|| io::Error::other("missing settings directory"))?;
    fs::create_dir_all(dir)?;
    let directory = fs::File::open(dir)?;
    directory.lock()?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    // An open window may predate a CLI change. Only persist edited fields.
    let mut current = serde_json::to_value(read(path)?)?;
    let old = serde_json::to_value(previous)?;
    for (key, value) in serde_json::to_value(next)?.as_object().unwrap() {
        if old[key] != *value {
            current[key] = value.clone();
        }
    }
    serde_json::to_writer_pretty(&mut file, &current)?;
    file.persist(path)?;
    Ok(())
}

#[test]
fn cli_and_desktop_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("arcade.json");
    fs::write(&path, r#"{"theme":0,"auto_check":true}"#).unwrap();
    let original = read(&path).unwrap();
    assert!(original.multi_stream);
    assert_eq!(original, Settings::default());
    let mut cli = original.clone();
    cli.multi_stream = false;
    cli.endpoint = "http://127.0.0.1:9010".into();
    write(&path, &original, &cli).unwrap();
    let mut gui = original.clone();
    gui.theme = 3;
    gui.auto_check = false;
    gui.dev = true;
    write(&path, &original, &gui).unwrap();
    gui.dev = false;
    gui.endpoint = cli.endpoint;
    gui.multi_stream = false;
    assert_eq!(read(&path).unwrap(), gui);
    assert!(!fs::read_to_string(path).unwrap().contains("dev"));
}
