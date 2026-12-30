use std::{
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
};

fn executable(path: &Path) -> bool {
    path.metadata()
        .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}
pub fn shell_path() -> impl Iterator<Item = PathBuf> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    std::env::split_paths(&path)
        .filter(|dir| {
            dir.is_absolute()
                && !(cfg!(target_os = "linux") && dir.ends_with("lib/oxe-arcade/usr/bin"))
        })
        .collect::<Vec<_>>()
        .into_iter()
}

pub fn on_path() -> bool {
    shell_path().any(|dir| executable(&dir.join("oxe")))
}

fn local_bin() -> Option<PathBuf> {
    std::env::home_dir()
        .map(|dir| dir.join(".local/bin/oxe"))
        .filter(|path| executable(path))
}

pub fn agent_binary(resolved: &Path) -> Option<PathBuf> {
    // Prefer a stable command for agent configs when an app bundle gets updated.
    let public = local_bin();
    public.or_else(|| (resolved.is_absolute() && executable(resolved)).then(|| resolved.to_owned()))
}
pub fn resolve_sibling_oxe() -> PathBuf {
    std::env::current_exe()
        .ok()
        .map(|p| p.with_file_name("oxe"))
        .filter(|p| executable(p))
        .or_else(|| {
            std::env::split_paths(&std::env::var_os("PATH")?)
                .filter(|d| d.is_absolute())
                .map(|d| d.join("oxe"))
                .find(|p| executable(p))
        })
        .or_else(local_bin)
        .unwrap_or_else(|| "oxe".into())
}

// Probe once during background discovery. A failed launch must never trigger a
// second invocation through the compatibility path.
pub fn use_launcher() -> Option<PathBuf> {
    let binary = resolve_sibling_oxe();
    let help = Command::new(&binary).arg("--help").output().ok()?;
    String::from_utf8_lossy(&help.stdout)
        .contains("oxe use ")
        .then_some(binary)
}

pub const TERMINALS: [&str; 5] = ["Auto", "Terminal.app", "Ghostty", "Alacritty", "Kitty"];

fn quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\"'\"'"))
}

pub fn command(
    launcher: Option<&Path>,
    claude: bool,
    address: std::net::SocketAddr,
    model: &str,
) -> String {
    let endpoint = format!("http://{address}");
    let model = quote(model);
    if let Some(binary) = launcher {
        let tool = if claude { "claude" } else { "codex" };
        return format!(
            "{} use {tool} --endpoint {endpoint} --model {model}",
            quote(&binary.to_string_lossy())
        );
    }
    if claude {
        format!(
            "env -u ANTHROPIC_AUTH_TOKEN -u ANTHROPIC_API_KEY -u CLAUDE_CODE_USE_BEDROCK -u CLAUDE_CODE_USE_VERTEX -u CLAUDE_CODE_USE_FOUNDRY -u CLAUDE_CODE_OAUTH_TOKEN -u ANTHROPIC_CUSTOM_HEADERS ANTHROPIC_BASE_URL={endpoint} ANTHROPIC_API_KEY=oxe-local claude --model {model}"
        )
    } else {
        let url = quote(&format!("model_providers.oxe.base_url=\"{endpoint}/v1\""));
        format!(
            "codex -c 'model_provider=\"oxe\"' -c 'model_providers.oxe.name=\"OXE\"' -c {url} -c 'model_providers.oxe.wire_api=\"responses\"' -c 'model_providers.oxe.supports_websockets=false' -m {model}"
        )
    }
}

pub fn launch(index: usize, line: &str) -> std::io::Result<()> {
    let index = if index < TERMINALS.len() { index } else { 0 };
    let mut cmd = if cfg!(target_os = "macos") && index <= 1 {
        let mut c = Command::new("/usr/bin/osascript");
        c.args([
            "-e",
            "on run argv",
            "-e",
            "tell application \"Terminal\"",
            "-e",
            "activate",
            "-e",
            "do script (item 1 of argv)",
            "-e",
            "end tell",
            "-e",
            "end run",
            "--",
            line,
        ]);
        c
    } else {
        let auto = || {
            let path = std::env::var_os("PATH").unwrap_or_default();
            [
                "xdg-terminal-exec",
                "x-terminal-emulator",
                "ghostty",
                "kitty",
                "alacritty",
                "gnome-terminal",
                "konsole",
                "xterm",
            ]
            .into_iter()
            .find(|name| std::env::split_paths(&path).any(|dir| executable(&dir.join(name))))
            .unwrap_or("x-terminal-emulator")
        };
        let terminal = match index {
            2 => "ghostty",
            3 => "alacritty",
            4 => "kitty",
            _ => auto(),
        };
        let mut c = if cfg!(target_os = "macos") {
            let mut c = Command::new("/usr/bin/open");
            c.args(["-na", TERMINALS[index], "--args"]);
            c
        } else {
            Command::new(terminal)
        };
        if matches!(terminal, "gnome-terminal" | "xdg-terminal-exec") {
            c.arg("--");
        } else if terminal != "kitty" {
            c.arg("-e");
        }
        c.args(["/bin/sh", "-lc", line]);
        c
    };
    if cfg!(target_os = "linux") {
        let mut child = cmd.spawn()?;
        std::thread::spawn(move || {
            let _ = child.wait();
        });
        return Ok(());
    }
    check_status(&mut cmd)
}
fn check_status(cmd: &mut Command) -> std::io::Result<()> {
    let status = cmd.status()?;
    if !status.success() {
        return Err(std::io::Error::other(format!(
            "{} returned {status}. Check terminal permissions or choose another terminal in Settings.",
            cmd.get_program().to_string_lossy()
        )));
    }
    Ok(())
}
#[test]
fn failed_launcher_is_reported() {
    assert!(
        check_status(&mut Command::new("false"))
            .unwrap_err()
            .to_string()
            .contains("Settings")
    );
}
#[test]
fn quotes_model_and_preserves_provider_toml() {
    let line = command(None, false, "127.0.0.1:8090".parse().unwrap(), "a'b $x");
    assert!(line.contains("supports_websockets=false"));
    assert!(
        command(
            Some(Path::new("/Applications/OXE Arcade.app/Contents/MacOS/oxe")),
            true,
            "127.0.0.1:8090".parse().unwrap(),
            "a"
        )
        .contains("oxe' use claude --endpoint http://127.0.0.1:8090 --model 'a'")
    );
    assert!(line.ends_with(r#"-m 'a'"'"'b $x'"#));
    assert!(line.contains(r#"'model_providers.oxe.wire_api="responses"'"#));
    let claude = command(None, true, "127.0.0.1:8090".parse().unwrap(), "a");
    assert!(claude.starts_with("env -u ANTHROPIC_AUTH_TOKEN -u ANTHROPIC_API_KEY "));
    assert!(claude.ends_with(
        "ANTHROPIC_BASE_URL=http://127.0.0.1:8090 ANTHROPIC_API_KEY=oxe-local claude --model 'a'"
    ));
}
