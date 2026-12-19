fn main() {
    use std::env::var;
    println!("cargo:rustc-check-cfg=cfg(nemo_asm)");
    println!("cargo:rustc-check-cfg=cfg(nemo_screen_asm)");
    println!("cargo:rerun-if-changed=src/mtp_screen.S");
    println!("cargo:rerun-if-env-changed=OXE_ASM_KERNELS");
    println!("cargo:rerun-if-changed=src/tiles.S");
    println!("cargo:rerun-if-changed=src/rotation.S");
    println!("cargo:rerun-if-changed=src/hc.S");
    println!("cargo:rerun-if-changed=src/graph/qk.S");
    if var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64")
        && var("CARGO_CFG_TARGET_ENDIAN").as_deref() == Ok("little")
        && var("OXE_ASM_KERNELS").as_deref() != Ok("off")
    {
        cc::Build::new()
            .file("src/mtp_screen.S")
            .flag("-march=armv8.2-a+dotprod")
            .compile("nemo_screen");
        println!("cargo:rustc-cfg=nemo_screen_asm");
        if var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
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
