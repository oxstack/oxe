use std::env;
fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rerun-if-changed=csrc/oxq2h.metal");
        println!("cargo:rerun-if-changed=csrc/oxq2h_metal.mm");
        cc::Build::new()
            .cpp(true)
            .flag("-std=c++17")
            .flag("-fobjc-arc")
            .flag("-ffp-contract=off")
            .file("csrc/oxq2h_metal.mm")
            .compile("oxq2h_metal");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
    println!("cargo:rustc-check-cfg=cfg(oxq2h_asm)");
    println!("cargo:rerun-if-env-changed=OXE_ASM_KERNELS");
    println!("cargo:rerun-if-changed=csrc/oxq2h_arm64.S");
    println!("cargo:rerun-if-changed=csrc/oxq2h_trellis_arm64.S");
    println!("cargo:rerun-if-changed=csrc/oxq2h_vq_arm64.S");
    println!("cargo:rerun-if-changed=csrc/oxq2h_vq_panel_arm64.S");
    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64")
        && matches!(
            env::var("CARGO_CFG_TARGET_OS").as_deref(),
            Ok("linux" | "macos")
        )
        && env::var("CARGO_CFG_TARGET_ENDIAN").as_deref() == Ok("little")
        && env::var("OXE_ASM_KERNELS").as_deref() != Ok("off")
    {
        cc::Build::new()
            .file("csrc/oxq2h_arm64.S")
            .file("csrc/oxq2h_trellis_arm64.S")
            .file("csrc/oxq2h_vq_arm64.S")
            .file("csrc/oxq2h_vq_panel_arm64.S")
            .compile("oxq2h");
        println!("cargo:rustc-cfg=oxq2h_asm");
    }
}
