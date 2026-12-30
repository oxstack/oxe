//! Foreground fleet agents. Keep inference credentials separate from pairing details.
use crate::{Engine, control, theme};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Read, Write},
    os::unix::fs::{MetadataExt, PermissionsExt},
    path::Path,
    process::{Command, Stdio},
};

type Result<T> = std::result::Result<T, &'static str>;
const KEY: &str = "cluster-join.key";
const API: &str = "cluster-api.key";
const HOST: &str = "cluster-host.key";
const FILE_ERROR: &str = "Check the private key files in the OXE config directory.";

pub fn mesh_address(value: &str) -> bool {
    value
        .strip_prefix("oxe://")
        .or_else(|| value.strip_prefix("iroh://"))
        .is_some_and(|id| {
            id.len() == 64
                && id
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        })
}

fn valid_key(value: &str) -> bool {
    (32..=256).contains(&value.len()) && value.bytes().all(|b| b.is_ascii_graphic())
}

fn read(path: &Path) -> Result<Option<String>> {
    let meta = match path.symlink_metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(FILE_ERROR),
        Ok(m) => m,
    };
    if !meta.is_file() || meta.mode() & 0o777 != 0o600 || meta.nlink() != 1 || meta.len() > 257 {
        return Err(FILE_ERROR);
    }
    let file = File::open(path).map_err(|_| FILE_ERROR)?;
    let opened = file.metadata().map_err(|_| FILE_ERROR)?;
    if opened.dev() != meta.dev() || opened.ino() != meta.ino() {
        return Err(FILE_ERROR);
    }
    let mut text = String::new();
    file.take(258)
        .read_to_string(&mut text)
        .map_err(|_| FILE_ERROR)?;
    let value = text.trim_end_matches('\n');
    valid_key(value)
        .then(|| Some(value.to_owned()))
        .ok_or(FILE_ERROR)
}

fn store(path: &Path, value: &str, replace: bool) -> Result<()> {
    let mut f = tempfile::NamedTempFile::new_in(path.parent().ok_or(FILE_ERROR)?)
        .map_err(|_| FILE_ERROR)?;
    f.as_file()
        .set_permissions(fs::Permissions::from_mode(0o600))
        .map_err(|_| FILE_ERROR)?;
    f.write_all(value.as_bytes()).map_err(|_| FILE_ERROR)?;
    if replace {
        f.persist(path).map_err(|_| FILE_ERROR)?;
    } else {
        f.persist_noclobber(path).map_err(|_| FILE_ERROR)?;
    }
    Ok(())
}

fn ensure(path: &Path) -> Result<String> {
    if let Some(value) = read(path)? {
        return Ok(value);
    }
    let mut bytes = [0u8; 32];
    File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .map_err(|_| "Cannot generate a private key.")?;
    let key = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    store(path, &key, false)?;
    Ok(key)
}

fn keys(dir: &Path, imported: Option<&str>) -> Result<()> {
    if imported.is_some_and(|k| !valid_key(k)) {
        return Err("Paste the complete Join Key from the master.");
    }
    fs::create_dir_all(dir).map_err(|_| FILE_ERROR)?;
    let path = dir.join(KEY);
    let current = read(&path)?;
    // Preserve our own master key across role changes. Never host with a
    // credential supplied by a different computer.
    let saved = dir.join(HOST);
    if let Some(value) = imported {
        if read(&saved)?.is_none() {
            if let Some(old) = &current {
                store(&saved, old, false)?;
            } else {
                ensure(&saved)?;
            }
        }
        store(&path, value, current.is_some())?;
    } else {
        if let Some(original) = read(&saved)? {
            store(&path, &original, current.is_some())?;
            fs::remove_file(saved).map_err(|_| FILE_ERROR)?;
        }
        ensure(&path)?;
        ensure(&dir.join(API))?;
    }
    Ok(())
}

pub fn copy_key() -> Result<String> {
    read(&theme::config().with_file_name(KEY))?.ok_or(FILE_ERROR)
}

fn command(dir: &Path, local: &str, worker: Option<(&str, &str)>) -> Result<Command> {
    let local = control::address(local)
        .filter(|a| a.port() != 8095)
        .ok_or("Choose a loopback engine address, e.g. http://127.0.0.1:8090.")?;
    let mut cmd = Command::new(crate::terminal::resolve_sibling_oxe());
    cmd.arg("cluster");
    if let Some((master, pin)) = worker {
        cmd.arg("join");
        if !mesh_address(master) {
            let valid_http = control::address(master).is_some()
                || master
                    .strip_prefix("http://")
                    .and_then(|s| s.parse::<std::net::SocketAddrV4>().ok())
                    .is_some_and(|a| a.ip().is_private() && a.port() != 0);
            if !valid_http || !mesh_address(pin) {
                return Err(
                    "Use a public oxe:// address or a local HTTP address with the master's oxe:// ID.",
                );
            }
            cmd.args(["--allow-peer", pin]);
        }
        cmd.args(["--master", master]);
    } else {
        cmd.args(["serve", "--api-key-file"]).arg(dir.join(API));
    }
    cmd.args([
        "--iroh",
        "--local",
        &format!("http://{local}"),
        "--join-key-file",
    ])
    .arg(dir.join(KEY));
    if let Some(path) = std::env::var_os("OXE_API_KEY_FILE").filter(|p| !p.is_empty()) {
        cmd.arg("--worker-key-file")
            .arg(std::path::absolute(path).map_err(|_| FILE_ERROR)?);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    Ok(cmd)
}

// Never derive the credential destination from settings or agent output.
pub const MASTER_URL: &str = "http://127.0.0.1:8095";
pub struct Master {
    pub origin: String,
    pub key: String,
}

pub enum Event {
    Ready(Master),
    Address(String),
    Status(&'static str),
}

fn event(line: &str, host: bool) -> Option<Event> {
    if host {
        return line
            .strip_prefix("oxe cluster listening on ")
            .filter(|s| mesh_address(s))
            .map(|s| Event::Address(s.into()));
    }
    match line {
        "oxe cluster membership: connected" => Some(Event::Status("Connected")),
        "oxe cluster membership: local unavailable" => Some(Event::Status(
            "Error · Start the local engine on Home. Retrying…",
        )),
        "oxe cluster membership: retrying" => Some(Event::Status(
            "Error · Check the address and Join Key. Retrying…",
        )),
        _ => None,
    }
}

pub fn start(
    local: &str,
    worker: Option<(&str, &str, &str)>,
) -> Result<(Engine, async_channel::Receiver<Event>)> {
    let dir = theme::config()
        .parent()
        .filter(|p| p.is_absolute())
        .ok_or(FILE_ERROR)?
        .to_owned();
    let mut cmd = command(&dir, local, worker.map(|(addr, pin, _)| (addr, pin)))?;
    keys(&dir, worker.map(|(_, _, key)| key))?;
    let mut master = if worker.is_none() {
        Some(Master {
            origin: MASTER_URL.into(),
            key: read(&dir.join(API))?.ok_or(FILE_ERROR)?,
        })
    } else {
        None
    };
    let mut child = cmd
        .spawn()
        .map_err(|_| "Could not start oxe. Check the app bundle or PATH.")?;
    let stderr = child.stderr.take();
    let child = Engine::new(child, local);
    let stderr = stderr.ok_or("No agent status stream.")?;
    let (tx, rx) = async_channel::bounded(8);
    let host = worker.is_none();
    std::thread::spawn(move || {
        for line in BufReader::new(stderr)
            .lines()
            .map_while(std::result::Result::ok)
        {
            let update = if line == format!("oxe cluster listening on {MASTER_URL}") {
                master.take().map(Event::Ready)
            } else {
                event(&line, host)
            };
            if let Some(update) = update
                && tx.send_blocking(update).is_err()
            {
                break;
            }
        }
    });
    Ok((child, rx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_keys_survive_role_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        keys(dir, None).unwrap();
        let path = dir.join(KEY);
        let own = read(&path).unwrap().unwrap();
        assert_eq!(own.len(), 64);
        assert!(own.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(read(&dir.join(API)).unwrap().unwrap() != own);
        keys(dir, None).unwrap();
        assert!(read(&path).unwrap().unwrap() == own);
        let imported = "a".repeat(64);
        keys(dir, Some(&imported)).unwrap();
        for file in [KEY, API, HOST] {
            assert_eq!(dir.join(file).metadata().unwrap().mode() & 0o777, 0o600);
        }
        assert!(read(&path).unwrap().unwrap() == imported);
        keys(dir, None).unwrap();
        assert!(read(&path).unwrap().unwrap() == own);
        assert!(keys(dir, Some("short")).is_err());
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(keys(dir, None).is_err());
        fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(dir.join(API), &path).unwrap();
        assert!(keys(dir, Some(&imported)).is_err());
        assert!(read(&path).is_err());
    }

    #[test]
    fn keyed_engine_is_passed_to_both_fleet_roles() {
        const CHILD: &str = "ARCADE_FLEET_KEY_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let file = tempfile::NamedTempFile::new().unwrap();
            assert!(
                Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", std::thread::current().name().unwrap()])
                    .env(CHILD, "1")
                    .env("OXE_API_KEY_FILE", file.path())
                    .status()
                    .unwrap()
                    .success()
            );
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let path = std::env::var_os("OXE_API_KEY_FILE").unwrap();
        let master = format!("oxe://{}", "b".repeat(64));
        for role in [None, Some((master.as_str(), ""))] {
            let cmd = command(tmp.path(), "http://127.0.0.1:8090", role).unwrap();
            let args: Vec<_> = cmd.get_args().collect();
            assert!(
                args.windows(2)
                    .any(|w| w[0] == "--worker-key-file" && w[1] == path)
            );
        }
    }

    #[test]
    fn only_file_paths_reach_agents() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        keys(dir, None).unwrap();
        let addr = format!("oxe://{}", "b".repeat(64));
        let local = "http://127.0.0.1:8090";
        for worker in [
            None,
            Some((addr.as_str(), "")),
            Some(("http://127.0.0.1:8095", addr.as_str())),
        ] {
            let cmd = command(dir, local, worker).unwrap();
            let args = cmd
                .get_args()
                .map(|s| s.to_str().unwrap())
                .collect::<Vec<_>>();
            assert!(args.contains(&"--iroh"));
            assert!(
                args.windows(2)
                    .any(|w| w == ["--join-key-file", dir.join(KEY).to_str().unwrap()])
            );
            assert_eq!(args.contains(&"--api-key-file"), worker.is_none());
            assert_eq!(
                args.contains(&"--allow-peer"),
                worker.is_some_and(|(s, _)| s.starts_with("http:"))
            );
            for name in [KEY, API] {
                assert!(
                    !args
                        .join(" ")
                        .contains(&read(&dir.join(name)).unwrap().unwrap())
                );
            }
        }
        for bad in [
            "http://a@127.0.0.1:8095",
            "http://127.0.0.1:0",
            "http://192.168.0.2:80/x",
            "http://127.0.0.1:8095?key=x",
            "http://8.8.8.8:80",
            "oxe://abc",
            "--master",
        ] {
            assert!(command(dir, local, Some((bad, &addr))).is_err());
        }
        assert!(command(dir, local, Some(("http://127.0.0.1:8095", ""))).is_err());
        assert!(command(dir, "http://0.0.0.0:8090", None).is_err());
        assert!(event("oxe cluster listening on http://127.0.0.1:8095", true).is_none());
        assert!(event(&format!("oxe cluster listening on {addr}?key=x"), true).is_none());
        assert!(event(&format!("oxe cluster listening on {addr}"), false).is_none());
        assert!(matches!(
            event("oxe cluster membership: connected", false),
            Some(Event::Status("Connected"))
        ));
    }
}

/// Only accept a private invitation on an explicit click. HTTP stays in the
/// manual flow with its transport warning and peer pin.
pub fn invitation(text: &str) -> Option<(&str, &str)> {
    let (address, key) = text.trim().strip_prefix("oxe-pair-v1 ")?.split_once(' ')?;
    (mesh_address(address) && valid_key(key)).then_some((address, key))
}
#[test]
fn invitation_requires_mesh_and_valid_key() {
    let addr = format!("oxe://{}", "a".repeat(64));
    let key = "x".repeat(32);
    let text = format!("oxe-pair-v1 {addr} {key}");
    assert_eq!(invitation(&text), Some((addr.as_str(), key.as_str())));
    for bad in [
        format!("oxe-pair-v1 http://127.0.0.1 {key}"),
        format!("oxe-pair-v1 {addr} short"),
        format!("{text} extra"),
    ] {
        assert!(invitation(&bad).is_none())
    }
}
