use std::process::Command;
pub const TERMINALS: [&str; 5] = ["Auto", "Terminal.app", "Ghostty", "Alacritty", "Kitty"];

fn quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\"'\"'"))
}

pub fn command(claude: bool, endpoint: &str, model: &str) -> String {
    let model = quote(model);
    if claude {
        format!(
            "env -u ANTHROPIC_AUTH_TOKEN ANTHROPIC_BASE_URL={} claude --model {model}",
            quote(endpoint)
        )
    } else {
        let url = quote(&format!("model_providers.oxe.base_url=\"{endpoint}/v1\""));
        format!(
            "codex -c 'model_provider=\"oxe\"' -c 'model_providers.oxe.name=\"OXE\"' -c {url} -c 'model_providers.oxe.wire_api=\"responses\"' -m {model}"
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
                "x-terminal-emulator",
                "ghostty",
                "kitty",
                "alacritty",
                "gnome-terminal",
                "konsole",
                "xterm",
            ]
            .into_iter()
            .find(|name| std::env::split_paths(&path).any(|dir| dir.join(name).is_file()))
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
        if terminal == "gnome-terminal" {
            c.arg("--");
        } else if terminal != "kitty" {
            c.arg("-e");
        }
        c.args(["/bin/sh", "-lc", line]);
        c
    };
    let mut child = cmd.spawn()?;
    std::thread::spawn(move || child.wait());
    Ok(())
}
#[test]
fn quotes_model_and_preserves_provider_toml() {
    let line = command(false, "http://localhost:8090", "a'b $x");
    assert!(line.ends_with(r#"-m 'a'"'"'b $x'"#));
    assert!(line.contains(r#"'model_providers.oxe.wire_api="responses"'"#));
    assert!(
        command(true, "http://localhost:8090", "a").starts_with("env -u ANTHROPIC_AUTH_TOKEN ")
    );
}
