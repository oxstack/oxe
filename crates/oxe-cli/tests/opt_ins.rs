//! Check user-visible output through the actual argument dispatcher.
use oxe_control::opt_ins;
use std::{net::TcpListener, process::Command};

const OXE: &str = env!("CARGO_BIN_EXE_oxe");

#[test]
fn help_includes_the_shared_explanations() {
    for (command, expected) in [
        ("models", opt_ins::model_help()),
        (
            "settings",
            opt_ins::globals()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("\n"),
        ),
        ("serve", opt_ins::TRUST.to_string()),
    ] {
        let output = Command::new(OXE)
            .args([command, "--help"])
            .output()
            .unwrap();
        assert!(output.status.success());
        assert!(
            String::from_utf8(output.stdout)
                .unwrap()
                .contains(&expected),
            "{command}"
        );
    }
}

#[test]
fn serve_emits_one_warning_without_values() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("models.toml");
    std::fs::write(
        &path,
        "version = 1\n[environment]\nOXE_DEFINED = 'configured'\n",
    )
    .unwrap();
    // Fail at bind after the real child environment has been assembled.
    let occupied = TcpListener::bind("127.0.0.1:0").unwrap();
    let result = Command::new(OXE)
        .env_clear()
        .env("HOME", dir.path())
        .env("OXE_DEFINED", "parent")
        .env("OXE_VK_ATTN_F16", "1")
        .env("OXN_ATTENDED", "1")
        .env("OXE_UNKNOWN", "private-value")
        .env("OXN_UNKNOWN", "private-value")
        .args(["serve", "--allow-empty", "--config"])
        .arg(path)
        .arg("--listen")
        .arg(occupied.local_addr().unwrap().to_string())
        .output()
        .unwrap();
    assert!(!result.status.success());
    let stderr = String::from_utf8(result.stderr).unwrap();
    let warnings: Vec<_> = stderr
        .lines()
        .filter(|line| line.contains("oxe serve warning"))
        .collect();
    assert_eq!(warnings.len(), 1, "{stderr}");
    assert!(warnings[0].contains("OXE_UNKNOWN, OXN_UNKNOWN"));
    assert!(warnings[0].contains("oxe settings") && warnings[0].contains("models.toml"));
    for omitted in [
        "private-value",
        "OXE_DEFINED",
        "OXE_VK_ATTN_F16",
        "OXN_ATTENDED",
    ] {
        assert!(!stderr.contains(omitted), "{stderr}");
    }
}
