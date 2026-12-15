//! Use Python's independent tar writer and HTTP server for release fixtures.
#[cfg(target_arch = "aarch64")]
#[test]
fn update_round_trip() {
    let status = std::process::Command::new("python3")
        .args([
            "-I",
            "tests/update_fixture.py",
            env!("CARGO_BIN_EXE_oxe"),
            env!("CARGO_PKG_VERSION"),
        ])
        .status()
        .unwrap();
    assert!(status.success());
}
