// SPDX-License-Identifier: MIT
fn main() {
    println!("cargo:rerun-if-changed=csrc");
    if std::env::var("CARGO_CFG_TARGET_ARCH").unwrap() == "aarch64" {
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
