//! Login entries belong to the standalone app. Never overwrite a user's own unit.
use crate::{Engine as OwnedChild, client::Result, terminal::resolve_sibling_oxe};
use std::{
    fs,
    io::{Read, Write},
    net::SocketAddr,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicBool, Ordering},
};

#[derive(Clone, Copy, PartialEq)]
pub enum Item {
    Engine,
    Arcade,
}
use Item::*;

// Let oxe serve resolve multi_stream at each start. A hard-coded zero in
// a login file would silently override subsequent CLI and Arcade changes.
pub fn engine_args(addr: SocketAddr) -> [String; 4] {
    [
        "serve".into(),
        "--allow-empty".into(),
        "--listen".into(),
        addr.to_string(),
    ]
}

#[cfg(any(not(target_os = "macos"), test))]
const ENGINE_LIMITS: &str = "MemorySwapMax=0\nLimitMEMLOCK=infinity\nTimeoutStopSec=15\nSendSIGKILL=no\nNoNewPrivileges=true";

const MARK: &str = "Managed by OXE Arcade";
impl Item {
    pub fn descriptor(self) -> oxe_control::opt_ins::Descriptor {
        match self {
            Engine => oxe_control::opt_ins::BACKGROUND,
            Arcade => oxe_control::opt_ins::OPEN_APP,
        }
    }
    #[cfg(any(target_os = "macos", test))]
    fn label(self) -> &'static str {
        match self {
            Engine
                if std::env::home_dir().is_some_and(|h| {
                    h.join("Library/LaunchAgents/eu.oxstack.oxe.serve.plist")
                        .is_file()
                }) =>
            {
                "eu.oxstack.oxe.serve"
            }
            Engine => "eu.oxstack.oxe",
            Arcade => "eu.oxstack.oxe.arcade",
        }
    }
    fn path(self) -> Result<PathBuf> {
        let home = std::env::home_dir().ok_or("Home directory unavailable")?;
        #[cfg(target_os = "macos")]
        return Ok(home.join(format!("Library/LaunchAgents/{}.plist", self.label())));
        #[cfg(not(target_os = "macos"))]
        Ok(std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .unwrap_or_else(|| home.join(".config"))
            .join(match self {
                Engine => "systemd/user/oxe.service",
                Arcade => "autostart/oxe-arcade.desktop",
            }))
    }
    pub fn enabled(self) -> bool {
        #[cfg(not(target_os = "macos"))]
        match self {
            Engine => Command::new("systemctl")
                .args(["--user", "is-enabled", "oxe.service"])
                .output()
                .is_ok_and(|out| out.status.success() && systemd_enabled(&out.stdout)),
            Arcade => self.path().is_ok_and(|path| path.is_file()),
        }
        #[cfg(target_os = "macos")]
        {
            let Ok(path) = self.path() else { return false };
            let domain = format!("gui/{}", rustix::process::getuid().as_raw());
            if self == Arcade {
                // The GUI plist takes effect next login. Bootstrapping it now
                // would open a second window.
                return path.is_file()
                    && Command::new("/bin/launchctl")
                        .args(["print-disabled", &domain])
                        .output()
                        .is_ok_and(|out| {
                            out.status.success()
                                && !String::from_utf8_lossy(&out.stdout).lines().any(|line| {
                                    line.trim() == format!("\"{}\" => disabled", self.label())
                                })
                        });
            }
            let loaded = |label: &str| {
                path.with_file_name(format!("{label}.plist")).is_file()
                    && Command::new("/bin/launchctl")
                        .args(["print", &format!("{domain}/{label}")])
                        .output()
                        .is_ok_and(|out| out.status.success())
            };
            loaded(self.label()) || loaded("eu.oxstack.oxe")
        }
    }
}

#[cfg(any(not(target_os = "macos"), test))]
fn systemd_enabled(stdout: &[u8]) -> bool {
    matches!(stdout.trim_ascii(), b"enabled" | b"static")
}

fn owned(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Ok(meta)
            if meta.is_file()
                && meta.len() < 65536
                && fs::read_to_string(path)?.lines().any(|s| {
                    matches!(
                        s,
                        "<!-- Managed by OXE Arcade -->" | "# Managed by OXE Arcade"
                    )
                }) =>
        {
            Ok(true)
        }
        Err(e) => Err(e.into()),
        _ => Err(format!("Existing {} is managed outside Arcade", path.display()).into()),
    }
}
fn service_text(path: &Path) -> Option<String> {
    const LIMIT: u64 = 64 << 10;
    let mut text = String::new();
    fs::File::open(path)
        .ok()?
        .take(LIMIT + 1)
        .read_to_string(&mut text)
        .ok()?;
    (text.len() as u64 <= LIMIT).then_some(text)
}

fn installer_owned(text: &str) -> bool {
    text.lines().any(|line| {
        matches!(
            line.trim(),
            "# Managed by oxe install.sh" | "<!-- Managed by oxe install.sh -->"
        )
    })
}

pub fn installer_managed() -> bool {
    Engine
        .path()
        .ok()
        .and_then(|p| service_text(&p))
        .is_some_and(|text| installer_owned(&text))
}

#[derive(Default)]
pub struct EngineService {
    pub listen: Option<SocketAddr>,
    pub installer_managed: bool,
}

impl EngineService {
    pub fn address_warning(&self, endpoint: &str) -> Option<String> {
        let addr = crate::control::address(endpoint)?;
        let listen = self.listen?;
        (listen.port() != addr.port()).then(|| {
            format!(
                "Background service listens at {listen}. Arcade is set to port {}.",
                addr.port()
            )
        })
    }
}

pub fn engine_service() -> EngineService {
    Engine
        .path()
        .ok()
        .and_then(|p| service_text(&p))
        .map_or_else(EngineService::default, |text| EngineService {
            listen: listen_address(&text),
            installer_managed: installer_owned(&text),
        })
}

pub fn running() -> bool {
    #[cfg(target_os = "macos")]
    return Engine.enabled();
    #[cfg(not(target_os = "macos"))]
    Command::new("systemctl")
        .args(["--user", "is-active", "--quiet", "oxe.service"])
        .status()
        .is_ok_and(|status| status.success())
}

fn literal(path: &Path) -> Result<&str> {
    let s = path.to_str().ok_or("Path must be UTF-8")?;
    if !path.is_absolute() || s.chars().any(char::is_control) {
        return Err("Invalid login path".into());
    }
    Ok(s)
}

#[cfg(any(target_os = "macos", test))]
fn plist(item: Item, exe: &Path, logs: &Path, addr: SocketAddr) -> Result<String> {
    fn xml(p: &Path) -> Result<String> {
        Ok(literal(p)?
            .replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace('"', "&quot;")
            .replace('\'', "&apos;"))
    }
    let (args, extra) = match item {
        Engine => (
            engine_args(addr)
                .map(|arg| format!("<string>{arg}</string>"))
                .concat(),
            format!(
                r#"
<key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
<key>StandardOutPath</key><string>{}/serve.log</string>
<key>StandardErrorPath</key><string>{}/serve.err.log</string>"#,
                xml(logs)?,
                xml(logs)?
            ),
        ),
        Arcade => (String::new(), String::new()),
    };
    Ok(format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!-- {MARK} -->
<plist version="1.0"><dict>
<key>Label</key><string>{}</string>
<key>ProgramArguments</key><array><string>{}</string>{args}</array>
<key>RunAtLoad</key><true/>{extra}
</dict></plist>
"#,
        item.label(),
        xml(exe)?
    ))
}

#[cfg(any(not(target_os = "macos"), test))]
fn linux_entry(item: Item, exe: &Path, addr: SocketAddr) -> Result<String> {
    let path = literal(exe)?.replace('%', "%%");
    Ok(match item {
        Engine => format!(
            "# {MARK}\n[Unit]\nDescription=OXE local engine\n[Service]\nExecStart=:\"{}\" {}\nRestart=on-failure\nRestartSec=5\n{ENGINE_LIMITS}\n[Install]\nWantedBy=default.target\n",
            path.replace('\\', "\\\\").replace('"', "\\\""),
            engine_args(addr).join(" ")
        ),
        Arcade => {
            let escaped = path
                .replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('$', "\\$")
                .replace('`', "\\`")
                // Desktop Entry string unescaping runs before Exec argument unquoting.
                .replace('\\', "\\\\");
            format!(
                "# {MARK}\n[Desktop Entry]\nType=Application\nName=OXE Arcade\nExec=\"{escaped}\"\nTerminal=false\n"
            )
        }
    })
}

#[cfg(not(target_os = "macos"))]
fn engine_limits_current(text: &str) -> bool {
    ENGINE_LIMITS
        .lines()
        .all(|setting| text.lines().any(|line| line == setting))
}

fn run(cmd: &mut Command) -> Result<()> {
    let output = cmd.output()?;
    if !output.status.success() {
        return Err(format!(
            "{}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    Ok(())
}
#[cfg(target_os = "macos")]
fn unloaded(code: Option<i32>, stderr: &str) -> bool {
    let msg = stderr.to_ascii_lowercase();
    ![
        "permission denied",
        "operation not permitted",
        "invalid domain",
        "could not find domain",
        "bad domain",
        "domain does not exist",
    ]
    .iter()
    .any(|error| msg.contains(error))
        && (code == Some(3)
            || msg.contains("no such process")
            || msg.contains("could not find specified service")
            || msg.contains("could not find service"))
}

#[cfg(target_os = "macos")]
fn bootout(
    code: Option<i32>,
    stderr: &str,
    absent: impl FnOnce() -> std::io::Result<bool>,
) -> Result<()> {
    if code == Some(0)
        || unloaded(code, stderr)
        || (code == Some(5)
            && stderr.to_ascii_lowercase().contains("input/output error")
            && absent()?)
    {
        return Ok(());
    }
    Err(format!("launchctl bootout ({code:?}): {stderr}").into())
}

#[cfg(target_os = "macos")]
fn service(enable: bool, path: &Path) -> Result<()> {
    let domain = format!("gui/{}", rustix::process::getuid().as_raw());
    let mut cmd = Command::new("/bin/launchctl");
    if enable {
        run(cmd.args(["bootstrap", &domain]).arg(path))
    } else {
        let target = format!("{domain}/{}", Engine.label());
        let out = cmd.args(["bootout", &target]).output()?;
        bootout(
            out.status.code(),
            &String::from_utf8_lossy(&out.stderr),
            || {
                let status = Command::new("/bin/launchctl")
                    .args(["print", &target])
                    .output()?;
                Ok(!status.status.success()
                    && unloaded(
                        status.status.code(),
                        &String::from_utf8_lossy(&status.stderr),
                    ))
            },
        )
    }
}
#[cfg(not(target_os = "macos"))]
fn service(enable: bool, _: &Path) -> Result<()> {
    let systemctl = || {
        let mut cmd = Command::new("systemctl");
        cmd.arg("--user");
        cmd
    };
    if enable {
        run(systemctl().arg("daemon-reload"))?;
    }
    run(systemctl().args([
        if enable { "enable" } else { "disable" },
        "--now",
        "oxe.service",
    ]))
}

fn write_new(path: &Path, body: &str) -> Result<()> {
    let dir = path.parent().ok_or("Missing login directory")?;
    fs::create_dir_all(dir)?;
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    temp.write_all(body.as_bytes())?;
    temp.persist_noclobber(path)?;
    Ok(())
}

fn disable(path: &Path, stop: impl FnOnce() -> Result<()>) -> Result<()> {
    stop()?;
    fs::remove_file(path)?;
    Ok(())
}

fn listen_address(text: &str) -> Option<SocketAddr> {
    let compact;
    let args: Vec<&str> = if let Some(exec) = text
        .lines()
        .find_map(|line| line.trim().strip_prefix("ExecStart="))
    {
        exec.split_whitespace().collect()
    } else {
        compact = text.lines().map(str::trim).collect::<String>();
        compact
            .split_once("<key>ProgramArguments</key>")?
            .1
            .split_once("</array>")?
            .0
            .split("<string>")
            .filter_map(|arg| arg.split_once("</string>").map(|(value, _)| value))
            .collect()
    };
    let args = &args[args.iter().position(|arg| *arg == "serve")? + 1..];
    match args.iter().position(|arg| *arg == "--listen") {
        Some(i) => args.get(i + 1)?.trim_matches('"').parse().ok(),
        None => Some(SocketAddr::from(([127, 0, 0, 1], 8090))),
    }
}

fn matches_address(text: &str, addr: SocketAddr) -> bool {
    listen_address(text) == Some(addr)
}

pub fn configured(addr: SocketAddr) -> bool {
    Engine.path().is_ok_and(|path| {
        service_text(&path).is_some_and(|text| {
            matches_address(&text, addr)
                && (installer_owned(&text) || owned(&path).unwrap_or(false))
        })
    })
}

pub fn start_background(addr: SocketAddr) -> Result<()> {
    if !configured(addr) {
        return Err("The background engine is managed outside Arcade.".into());
    }
    #[cfg(target_os = "macos")]
    return run(Command::new("/bin/launchctl").args([
        "kickstart",
        &format!(
            "gui/{}/{}",
            rustix::process::getuid().as_raw(),
            Engine.label()
        ),
    ]));
    #[cfg(not(target_os = "macos"))]
    run(Command::new("systemctl").args(["--user", "start", "oxe.service"]))
}

// Called on the desktop background worker, after validating the unit.
pub(crate) fn handoff_with_cancel(
    child: &mut Option<OwnedChild>,
    cancelled: &AtomicBool,
    start: impl FnOnce() -> Result<()>,
) -> Result<()> {
    if cancelled.load(Ordering::Acquire) {
        if let Some(waiter) = child.take().and_then(OwnedChild::shutdown) {
            waiter.wait();
        }
        return Err("Cancelled while quitting.".into());
    }
    if let Some(waiter) = child.take().and_then(OwnedChild::shutdown) {
        waiter.wait();
    }
    if cancelled.load(Ordering::Acquire) {
        return Err("Cancelled while quitting.".into());
    }
    start()
}

#[cfg(test)]
fn handoff(child: &mut Option<OwnedChild>, start: impl FnOnce() -> Result<()>) -> Result<()> {
    let never = AtomicBool::new(false);
    handoff_with_cancel(child, &never, start)
}

pub fn change_with_cancel(
    item: Item,
    enable: bool,
    addr: Option<SocketAddr>,
    child: &mut Option<OwnedChild>,
    cancelled: &AtomicBool,
) -> Result<()> {
    if cancelled.load(Ordering::Acquire) {
        return Err("Cancelled while quitting.".into());
    }
    let path = item.path()?;
    if item == Engine && service_text(&path).is_some_and(|text| installer_owned(&text)) {
        return Err("The background engine is managed by the OXE installer.".into());
    }
    if !enable && !owned(&path)? && item.enabled() {
        return Err("This login service is managed outside Arcade.".into());
    }
    let addr = if enable && item == Engine {
        addr.filter(|a| a.ip().is_loopback() && a.port() != 0)
            .ok_or("Choose a loopback engine address first.")?
    } else {
        SocketAddr::from(([127, 0, 0, 1], 8090))
    };
    if owned(&path)? == enable {
        if !enable || item != Engine {
            return Ok(());
        }
        // Re-enabling a managed unit written by an earlier release must
        // also upgrade its service limits, even when the address matches.
        #[cfg(not(target_os = "macos"))]
        let current = engine_limits_current(&fs::read_to_string(&path)?);
        #[cfg(target_os = "macos")]
        let current = true;
        if current && configured(addr) {
            if !item.enabled() {
                return handoff_with_cancel(child, cancelled, || service(true, &path));
            }
            return Ok(());
        }
        if cancelled.load(Ordering::Acquire) {
            return Err("Cancelled while quitting.".into());
        }
        disable(&path, || service(false, &path))?;
    }
    if !enable {
        if item == Engine {
            return disable(&path, || service(false, &path));
        }
        fs::remove_file(path)?;
        return Ok(());
    }
    let exe = match item {
        Engine => resolve_sibling_oxe(),
        Arcade => std::env::current_exe()?,
    };
    #[cfg(target_os = "macos")]
    let body = {
        if !exe.ends_with(match item {
            Engine => "OXE Arcade.app/Contents/MacOS/oxe",
            Arcade => "OXE Arcade.app/Contents/MacOS/OXE Arcade",
        }) || exe.starts_with("/Volumes")
        {
            return Err("Move OXE Arcade.app to Applications before enabling login.".into());
        }
        let logs = std::env::home_dir()
            .ok_or("Missing home")?
            .join("Library/Logs/oxe");
        if item == Engine {
            fs::create_dir_all(&logs)?;
        }
        plist(item, &exe, &logs, addr)?
    };
    #[cfg(not(target_os = "macos"))]
    let body = linux_entry(item, &exe, addr)?;
    if cancelled.load(Ordering::Acquire) {
        return Err("Cancelled while quitting.".into());
    }
    write_new(&path, &body)?;
    // RunAtLoad for the GUI takes effect at next login, avoiding a second window now.
    if item == Engine
        && let Err(e) = handoff_with_cancel(child, cancelled, || service(true, &path))
    {
        let _ = fs::remove_file(path);
        return Err(e);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn handoff_waits_for_foreground_port_release() {
        use std::{
            io::{BufRead, BufReader},
            net::TcpListener,
            os::fd::OwnedFd,
            process::Stdio,
        };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut child = Command::new("/bin/sh")
            .args([
                "-c",
                "trap 'sleep 0.3; exit 0' TERM; echo ready; while :; do sleep 0.05; done",
            ])
            .stdin(Stdio::from(OwnedFd::from(listener)))
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        assert_eq!(lines.next().unwrap().unwrap(), "ready");
        assert!(TcpListener::bind(addr).is_err());
        let mut owned = Some(OwnedChild::new(child, &format!("http://{addr}")));
        let mut replacement = None;
        handoff(&mut owned, || {
            replacement = Some(TcpListener::bind(addr)?);
            Ok(())
        })
        .unwrap();
        assert!(owned.is_none() && replacement.is_some());
    }

    #[test]
    fn only_enabled_and_static_units_are_enabled() {
        assert!(systemd_enabled(b"enabled\n"));
        assert!(systemd_enabled(b"static\n"));
        for state in ["disabled", "masked", "enabled-runtime", "not-found", ""] {
            assert!(!systemd_enabled(state.as_bytes()));
        }
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn disable_unloaded_agent() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("agent.plist");
        for (code, msg, absent, ok) in [
            (3, "", false, true),
            (1, "No such process", false, true),
            (1, "Could not find specified service", false, true),
            (
                113,
                "Could not find service in domain for user gui: 501",
                false,
                true,
            ),
            (5, "Input/output error", true, true),
            (5, "Input/output error", false, false),
            (3, "Invalid domain", true, false),
            (1, "Permission denied", true, false),
        ] {
            fs::write(&path, "agent").unwrap();
            let result = disable(&path, || bootout(Some(code), msg, || Ok(absent)));
            assert_eq!(result.is_ok(), ok, "{msg}");
            assert_eq!(path.exists(), !ok);
        }
        assert!(disable(tmp.path(), || Ok(())).is_err());
    }

    #[test]
    fn login_and_foreground_follow_the_current_router_preference() {
        let addr = "127.0.0.1:8090".parse().unwrap();
        let args = engine_args(addr);
        assert_eq!(args[0], "serve");
        assert!(!args.iter().any(|a| a == "--fair-quantum-ms"));
        let mut settings = oxe_control::settings::Settings::default();
        assert_eq!(settings.quantum_override(None, None), None);
        settings.multi_stream = false;
        assert_eq!(settings.quantum_override(None, None), Some(0));
        assert_eq!(settings.quantum_override(None, Some("125")), None);
        assert_eq!(settings.quantum_override(Some(50), None), Some(50));
    }

    #[test]
    fn engine_unit_has_no_swap_and_dma_limits() {
        let addr = "127.0.0.1:8090".parse().unwrap();
        let path = Path::new("/bin/oxe");
        let unit = linux_entry(Engine, path, addr).unwrap();
        let desktop = linux_entry(Arcade, path, addr).unwrap();
        let service = unit
            .split_once("[Service]\n")
            .unwrap()
            .1
            .split_once("[Install]")
            .unwrap()
            .0;
        for setting in [
            "MemorySwapMax=0",
            "LimitMEMLOCK=infinity",
            "TimeoutStopSec=15",
            "SendSIGKILL=no",
            "NoNewPrivileges=true",
        ] {
            assert!(service.lines().any(|line| line == setting));
            assert!(!desktop.contains(setting));
        }
        #[cfg(not(target_os = "macos"))]
        {
            assert!(engine_limits_current(&unit));
            assert!(!engine_limits_current(&unit.replace("MemorySwapMax=0", "")));
        }
    }

    #[test]
    fn login_files_roundtrip_without_touching_home() {
        let tmp = tempfile::tempdir().unwrap();
        let addr: SocketAddr = "[::1]:9012".parse().unwrap();
        for item in [Engine, Arcade] {
            let bin = tmp
                .path()
                .join("A & <B> 'test'/OXE Arcade.app/Contents/MacOS")
                .join(if item == Engine { "oxe" } else { "OXE Arcade" });
            let file = tmp.path().join(item.label());
            write_new(&file, &plist(item, &bin, tmp.path(), addr).unwrap()).unwrap();
            assert!(owned(&file).unwrap());
            assert!(write_new(&file, "overwrite").is_err());
            #[cfg(target_os = "macos")]
            run(Command::new("/usr/bin/plutil").arg("-lint").arg(&file)).unwrap();
            let data = fs::read_to_string(file).unwrap();
            assert_eq!(matches_address(&data, addr), item == Engine);
            assert!(!matches_address(&data, "127.0.0.1:9012".parse().unwrap()));
            let doc = roxmltree::Document::parse(&data).unwrap();
            let args: Vec<_> = doc
                .descendants()
                .find(|n| n.has_tag_name("array"))
                .unwrap()
                .children()
                .filter_map(|n| n.text())
                .collect();
            assert_eq!(args[0], bin.to_str().unwrap());
            assert_eq!(
                &args[1..],
                if item == Engine {
                    &["serve", "--allow-empty", "--listen", "[::1]:9012"][..]
                } else {
                    &[]
                }
            );
            assert_eq!(
                data.contains("<key>SuccessfulExit</key><false/>"),
                item == Engine
            );
        }
        let path = tmp.path().join("My 100% App");
        let unit = linux_entry(Engine, &path, addr).unwrap();
        assert!(matches_address(&unit, addr));
        assert!(unit.contains(&engine_args(addr).join(" ")));
        assert!(!unit.contains("--fair-quantum-ms"));
        assert!(!matches_address(&unit, "127.0.0.1:9012".parse().unwrap()));
        let legacy = unit.replace(" --listen [::1]:9012", "");
        assert!(matches_address(&legacy, "127.0.0.1:8090".parse().unwrap()));
        assert!(!matches_address(&legacy, "[::1]:8090".parse().unwrap()));
        assert!(unit.contains("My 100%% App\" serve --allow-empty"));
        assert!(unit.contains("WantedBy=default.target"));
        let desktop = linux_entry(Arcade, &path, addr).unwrap();
        assert!(desktop.contains("Exec=\"/") && desktop.contains("My 100%% App\""));
        assert!(linux_entry(Engine, Path::new("/bad\nExecStart="), addr).is_err());
        let foreign = tmp.path().join("oxe.service");
        fs::write(&foreign, "custom").unwrap();
        assert!(owned(&foreign).is_err());
    }
}

#[test]
fn desktop_exec_escapes_both_string_and_argument_layers() {
    let exe = Path::new(r#"/tmp/a"$`\b"#);
    let entry = linux_entry(Arcade, exe, "127.0.0.1:8090".parse().unwrap()).unwrap();
    assert_eq!(
        entry.lines().find(|line| line.starts_with("Exec=")),
        Some(r#"Exec="/tmp/a\\"\\$\\`\\\\b""#)
    );
}
