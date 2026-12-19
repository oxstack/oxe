//! Standalone check for the draft kernel on hosts without the Flash graph.
#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use std::process::Command;

fn check(full: bool) {
    let dir = tempfile::tempdir().unwrap();
    let exe = dir.path().join("mtp-screen");
    let mut build = Command::new("g++");
    build.args(["-std=c++17", "-O3", "-fopenmp"]);
    #[cfg(target_arch = "aarch64")]
    build.args([
        "-march=armv8.2-a+dotprod",
        "-ffp-contract=fast",
        "-DFG_MTP_SCREEN_ASM",
        "csrc/mtp_screen_asm.S",
    ]);
    #[cfg(target_arch = "x86_64")]
    {
        build.arg("-ffp-contract=off");
        if std::is_x86_feature_detected!("avx2") {
            build.arg("-mavx2");
        }
    }
    assert!(build
        .arg("tests/mtp_screen.cpp")
        .arg("-o")
        .arg(&exe)
        .status()
        .unwrap()
        .success());
    let mut run = Command::new(exe);
    if full {
        run.arg("full");
    }
    assert!(run
        .env("OMP_NUM_THREADS", "8")
        .env("OMP_PROC_BIND", "true")
        .env("OMP_PLACES", "cores")
        .status()
        .unwrap()
        .success());
}

#[test]
fn draft_screen_matches_scalar_and_rescores_without_new() {
    check(false);
}

#[test]
#[ignore = "full synthetic 248320 x 2048 FP32 benchmark uses over 2 GiB"]
fn draft_screen_full_shape() {
    check(true);
}
