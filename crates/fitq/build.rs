// SPDX-License-Identifier: MIT
fn main() {
    println!("cargo:rerun-if-changed=../metal/src/archive.h");
    println!("cargo:rerun-if-changed=csrc");
    if std::env::var("CARGO_CFG_TARGET_ARCH").unwrap() == "aarch64" {
        if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
            cc::Build::new()
                .cpp(true)
                .flag("-std=c++17")
                .flag("-fobjc-arc")
                .file("csrc/fitq.mm")
                .compile("fitq_metal");
            println!("cargo:rustc-link-lib=framework=Metal");
            println!("cargo:rustc-link-lib=framework=Foundation");
        }
        cc::Build::new()
            .files([
                "csrc/fitq_dot_sdot.S",
                "csrc/fitq_dot_i8mm.S",
                "csrc/fitq_fwht128_a8.S",
                "csrc/fitq_epilogue.S",
            ])
            .compile("fitq_arm64");
    }
}
