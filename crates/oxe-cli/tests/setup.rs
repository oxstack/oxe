use serde_json::Value;
use std::{fs, os::unix::fs::PermissionsExt, path::Path, process::Command};

fn run(home: &Path, args: &[&str], ok: bool) -> Value {
    let bin = Path::new(env!("CARGO_BIN_EXE_oxe"));
    let out = Command::new(bin)
        .env("HOME", home)
        .env("PATH", bin.parent().unwrap())
        .arg("setup")
        .args(args)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(out.status.success(), ok, "{args:?} {out:?}");
    for stream in [&out.stdout, &out.stderr] {
        let s = String::from_utf8_lossy(stream);
        assert!(!s.contains("PRIVATE") && !s.contains("oxe-local"));
    }
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn lifecycle() {
    for (name, path, original) in [
        (
            "claude-code",
            ".claude/settings.json",
            r#"{"env":{"USER_SETTING":"PRIVATE"}}"#,
        ),
        (
            "codex",
            ".codex/config.toml",
            "[mcp_servers.other]\ncommand = 'PRIVATE'\n",
        ),
        (
            "cursor",
            ".cursor/mcp.json",
            r#"{"mcpServers":{"other":{"command":"PRIVATE"}}}"#,
        ),
        (
            "opencode",
            ".config/opencode/opencode.json",
            r#"{"provider":{"other":{"options":{"apiKey":"PRIVATE"}}}}"#,
        ),
        (
            "continue",
            ".continue/config.yaml",
            "name: User\nversion: 1.0.0\nschema: v1\nmodels:\n  - name: PRIVATE\n",
        ),
    ] {
        for existing in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let home = dir.path();
            let file = home.join(path);
            if existing {
                fs::create_dir_all(file.parent().unwrap()).unwrap();
                fs::write(&file, original).unwrap();
            }
            let status = || {
                run(home, &["--list"], true)
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|v| v["agent"] == name)
                    .unwrap()["status"]
                    .clone()
            };
            assert_eq!(status(), "not_configured");
            let preview = run(
                home,
                &[name, "--apply", "--dry-run", "--model", "demo"],
                true,
            );
            assert!(!home.join(".local").exists());
            assert_eq!(
                fs::read_to_string(&file).ok().as_deref(),
                existing.then_some(original)
            );
            let applied = run(home, &[name, "--apply", "--model", "demo"], true);
            assert_eq!(preview["changes"], applied["changes"]);
            assert_eq!(status(), "configured_by_oxe");
            for change in applied["changes"].as_array().unwrap() {
                let p = Path::new(change["path"].as_str().unwrap());
                assert_eq!(p.metadata().unwrap().permissions().mode() & 0o777, 0o600);
            }
            if existing {
                assert!(fs::read_to_string(&file).unwrap().contains("PRIVATE"))
            }
            run(home, &[name, "--check"], true);
            assert_eq!(
                run(home, &[name, "--apply", "--model", "demo"], true)["changes"],
                serde_json::json!([])
            );
            run(home, &[name, "--uninstall"], true);
            assert_eq!(
                fs::read_to_string(&file).ok().as_deref(),
                existing.then_some(original)
            );
            assert!(!home.join(".claude.json").exists());
            run(home, &[name, "--apply", "--no-mcp"], true);
            assert!(!home.join(".claude.json").exists());
            if name != "cursor" {
                run(home, &[name, "--check"], true);
                assert!(!fs::read_to_string(&file).unwrap().contains("--endpoint"));
            }
            run(home, &[name, "--uninstall"], true);
            assert_eq!(
                fs::read_to_string(&file).ok().as_deref(),
                existing.then_some(original)
            );
        }
    }
}

#[test]
fn drift_and_collision() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path();
    let file = home.join(".cursor/mcp.json");
    run(home, &["cursor", "--apply"], true);
    let mut doc: Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
    doc["extra"] = serde_json::json!("PRIVATE");
    fs::write(&file, doc.to_string()).unwrap();
    run(home, &["cursor", "--uninstall"], true);
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(&file).unwrap()).unwrap(),
        serde_json::json!({"extra":"PRIVATE"})
    );
    doc["mcpServers"]["oxe"]["command"] = serde_json::json!("PRIVATE");
    fs::write(&file, doc.to_string()).unwrap();
    run(home, &["cursor", "--apply"], false);
    run(home, &["cursor", "--uninstall"], true);
    assert_eq!(fs::read_to_string(file).unwrap(), doc.to_string());
}

#[test]
fn live_check_uses_installed_origin() {
    use std::io::{BufRead, Write};
    let home = tempfile::tempdir().unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    run(
        home.path(),
        &[
            "codex", "--apply", "--url", &url, "--model", "custom", "--no-mcp",
        ],
        true,
    );
    let probe = std::thread::spawn(move || {
        for (path, body) in [
            ("/health", ""),
            ("/v1/models", r#"{"data":[{"id":"custom"}]}"#),
        ] {
            let (mut stream, _) = listener.accept().unwrap();
            let mut lines = std::io::BufReader::new(&stream).lines();
            assert_eq!(
                lines.next().unwrap().unwrap(),
                format!("GET {path} HTTP/1.1")
            );
            while !lines.next().unwrap().unwrap().is_empty() {}
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        }
    });
    run(home.path(), &["codex", "--check", "--live"], true);
    probe.join().unwrap();
    run(home.path(), &["codex", "--check", "--live"], false);
}

#[test]
fn codex_mcp_only_preserves_chat_configuration() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path();
    let path = home.join(".codex/config.toml");
    fs::create_dir(path.parent().unwrap()).unwrap();
    let original = "model='kept'\nmodel_provider='other'\n[model_providers.other]\nname='other'\n";
    fs::write(&path, original).unwrap();
    for conflict in ["--no-mcp", "--no-fast"] {
        run(home, &["codex", "--mcp-only", conflict], false);
    }
    run(home, &["codex", "--mcp-only", "--apply", "--dry-run"], true);
    assert_eq!(fs::read_to_string(&path).unwrap(), original);
    run(home, &["codex", "--mcp-only", "--apply", "--check"], true);
    let text = fs::read_to_string(&path).unwrap();
    let doc = text.parse::<toml_edit::DocumentMut>().unwrap();
    assert_eq!(doc["model"].as_str(), Some("kept"));
    assert_eq!(doc["model_provider"].as_str(), Some("other"));
    assert!(doc["model_providers"].get("oxe").is_none());
    assert_eq!(doc["mcp_servers"]["oxe"]["command"].as_str(), Some("oxe"));
    run(home, &["codex", "--uninstall"], true);
    assert_eq!(fs::read_to_string(path).unwrap(), original);
}
