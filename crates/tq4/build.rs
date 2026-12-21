fn main() {
    use std::env::var;
    println!("cargo:rerun-if-env-changed=OXE_ASM_KERNELS");
    println!("cargo:rustc-check-cfg=cfg(nemo_tq4_asm)");
    println!("cargo:rerun-if-changed=csrc/oxe_tq4_arm64.S");
    println!("cargo:rerun-if-changed=../kernels-sys/csrc/oxe_asm_macros.h");
    if var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64")
        && var("CARGO_CFG_TARGET_ENDIAN").as_deref() == Ok("little")
        && var("OXE_ASM_KERNELS").as_deref() != Ok("off")
    {
        let os = var("CARGO_CFG_TARGET_OS").unwrap();
        if matches!(os.as_str(), "linux" | "macos") {
            cc::Build::new()
                .file("csrc/oxe_tq4_arm64.S")
                .compile("nemo_tq4");
            println!("cargo:rustc-cfg=nemo_tq4_asm");
        }
    }
}
