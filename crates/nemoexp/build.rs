fn main() {
    use std::env::var;
    println!("cargo:rustc-check-cfg=cfg(nemo_asm)");
    println!("cargo:rerun-if-env-changed=OXE_ASM_KERNELS");
    println!("cargo:rerun-if-changed=src/tiles.S");
    println!("cargo:rerun-if-changed=src/rotation.S");
    println!("cargo:rerun-if-changed=src/hc.S");
    println!("cargo:rerun-if-changed=src/graph/qk.S");
    println!("cargo:rustc-check-cfg=cfg(nemo_q4_asm)");
    println!("cargo:rerun-if-changed=src/q4.S");
    if var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64")
        && var("CARGO_CFG_TARGET_ENDIAN").as_deref() == Ok("little")
        && var("OXE_ASM_KERNELS").as_deref() != Ok("off")
    {
        let os = var("CARGO_CFG_TARGET_OS").unwrap();
        if matches!(os.as_str(), "linux" | "macos") {
            cc::Build::new().file("src/q4.S").compile("nemo_q4");
            println!("cargo:rustc-cfg=nemo_q4_asm");
        }
        if os != "linux" {
            return;
        }
        cc::Build::new()
            .file("src/tiles.S")
            .file("src/rotation.S")
            .file("src/hc.S")
            .file("src/graph/qk.S")
            .compile("nemo_tiles");
        println!("cargo:rustc-cfg=nemo_asm");
    }
}
