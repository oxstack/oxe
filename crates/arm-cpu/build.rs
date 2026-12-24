//! Shared Linux AArch64 compiler policy. Keep explicit ISA floors for assembly.
use std::{env, process::Command};

fn major(text: &str, marker: &str) -> Option<u32> {
    text.split_once(marker)?
        .1
        .trim_start()
        .split('.')
        .next()?
        .parse()
        .ok()
}

pub fn configure(build: &mut cc::Build, fallback: &str, bitcode: bool) -> String {
    println!("cargo:rerun-if-changed=../arm-cpu/build.rs");
    for key in [
        "OXE_C_TARGET_CPU",
        "OXE_CLANG_THINLTO",
        "CARGO_ENCODED_RUSTFLAGS",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let mut flag = fallback.to_owned();
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        let flags = env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
        let cpu = env::var("OXE_C_TARGET_CPU").ok().or_else(|| {
            flags
                .split('\x1f')
                .rev()
                .find_map(|s| s.trim_start_matches("-C").strip_prefix("target-cpu="))
                .filter(|&v| v == "oryon-1")
                .map(str::to_owned)
        });
        if let Some(cpu) = cpu.filter(|s| {
            !s.is_empty()
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        }) {
            let candidate = format!("-mcpu={cpu}+dotprod+i8mm+fp16+fp16fml+bf16+nosve+nosme");
            if build.is_flag_supported(&candidate).unwrap_or(false) {
                flag = candidate;
            }
        }
        if bitcode && env::var("OXE_CLANG_THINLTO").as_deref() == Ok("1") {
            let tool = build.get_compiler();
            let version = |mut cmd: Command, arg: &str| {
                cmd.arg(arg)
                    .output()
                    .ok()
                    .filter(|r| r.status.success())
                    .map(|r| String::from_utf8_lossy(&r.stdout).into_owned())
                    .unwrap_or_default()
            };
            let llvm = major(
                &version(Command::new(env::var_os("RUSTC").unwrap()), "-vV"),
                "LLVM version:",
            );
            let clang = major(&version(tool.to_command(), "--version"), "clang version ");
            if tool.is_like_clang()
                && llvm.is_some()
                && llvm == clang
                && flags.contains("linker-plugin-lto")
                && flags.contains("-fuse-ld=lld")
                && build.is_flag_supported("-flto=thin").unwrap_or(false)
            {
                // Implicit contraction changes the rounding of scalar reference
                // rows relative to the explicit SIMD and assembly projections.
                build
                    .flag("-ffp-contract=off")
                    .flag("-flto=thin")
                    .archiver("llvm-ar");
            } else {
                println!("cargo:warning=Skipping ThinLTO (requires matching clang and Rust LLVM, linker-plugin-lto and lld)");
            }
        }
    }
    if !flag.is_empty() {
        build.flag(&flag);
    }
    flag
}
