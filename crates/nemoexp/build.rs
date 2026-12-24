#[path = "../arm-cpu/build.rs"]
mod arm_flags;
fn main() {
    use std::env::var;
    if var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rerun-if-changed=csrc/nemo.metal");
        println!("cargo:rerun-if-changed=csrc/nemo_metal.mm");
        println!("cargo:rerun-if-changed=csrc/nemo_dsa.mm");
        println!("cargo:rerun-if-changed=csrc/nemo_dsa.metal");
        let out = std::path::PathBuf::from(var("OUT_DIR").unwrap());
        let src = std::fs::read_to_string("csrc/nemo.metal").unwrap();
        std::fs::write(out.join("nemo.inc"), format!(r#"R"msl({src})msl""#)).unwrap();
        let dsa = std::fs::read_to_string("csrc/nemo_dsa.metal").unwrap();
        std::fs::write(out.join("nemo_dsa.inc"), format!(r#"R"msl({dsa})msl""#)).unwrap();
        cc::Build::new()
            .cpp(true)
            .std("c++17")
            .flag("-fobjc-arc")
            .include(out)
            .file("csrc/nemo_metal.mm")
            .file("csrc/nemo_dsa.mm")
            .compile("nemo_metal");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
    println!("cargo:rustc-check-cfg=cfg(nemo_block_asm)");
    println!("cargo:rerun-if-changed=src/spectral_w1.S");
    println!("cargo:rerun-if-changed=src/mxfp4_decode.S");
    println!("cargo:rerun-if-changed=src/mxfp4_fp16.S");
    println!("cargo:rerun-if-changed=src/mxfp4_sdot.S");
    println!("cargo:rerun-if-changed=src/e4m3.S");
    println!("cargo:rerun-if-changed=src/quant32.S");
    println!("cargo:rerun-if-changed=src/native16.S");
    println!("cargo:rerun-if-changed=src/q5_batch.S");
    println!("cargo:rerun-if-changed=src/q5_planes.S");
    println!("cargo:rerun-if-changed=src/q4_sparse.S");
    println!("cargo:rerun-if-changed=src/q4_i8mm.S");
    println!("cargo:rustc-check-cfg=cfg(nemo_asm)");
    println!("cargo:rustc-check-cfg=cfg(nemo_stq_asm)");
    println!("cargo:rustc-check-cfg=cfg(nemo_graph_asm)");
    println!("cargo:rerun-if-changed=src/gdp.S");
    println!("cargo:rerun-if-changed=src/graph/dsa.S");
    println!("cargo:rerun-if-changed=src/graph/reflect.S");
    println!("cargo:rerun-if-changed=../kernels-sys/csrc/oxe_asm_macros.h");
    println!("cargo:rustc-check-cfg=cfg(nemo_screen_asm)");
    println!("cargo:rerun-if-changed=src/mtp_screen.S");
    println!("cargo:rerun-if-env-changed=OXE_ASM_KERNELS");
    println!("cargo:rerun-if-changed=src/tiles.S");
    println!("cargo:rerun-if-changed=src/rotation.S");
    println!("cargo:rerun-if-changed=src/hc.S");
    println!("cargo:rerun-if-changed=src/fp8_batch.S");
    println!("cargo:rustc-check-cfg=cfg(nemo_batch_asm)");
    println!("cargo:rerun-if-changed=src/graph/qk.S");
    println!("cargo:rustc-check-cfg=cfg(nemo_q4_asm)");
    println!("cargo:rerun-if-changed=src/q4.S");
    println!("cargo:rustc-check-cfg=cfg(nemo_router_asm)");
    println!("cargo:rerun-if-changed=src/router.S");
    println!("cargo:rerun-if-changed=../kernels-sys/csrc/oxe_asm_macros.h");
    if var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64")
        && var("CARGO_CFG_TARGET_ENDIAN").as_deref() == Ok("little")
        && var("OXE_ASM_KERNELS").as_deref() != Ok("off")
    {
        let os = var("CARGO_CFG_TARGET_OS").unwrap();
        let asm_build = || {
            let mut b = cc::Build::new();
            arm_flags::configure(&mut b, "", false);
            b
        };
        if matches!(os.as_str(), "linux" | "macos") {
            println!("cargo:rustc-cfg=nemo_stq_asm");
            let mxfp4 = || {
                let mut build = asm_build();
                if var("CARGO_FEATURE_MXFP4_LOAD_PAIR").is_ok() {
                    build.define("NEMO_MXFP4_LOAD_PAIR", None);
                }
                build
            };
            mxfp4()
                .files([
                    "src/spectral_w1.S",
                    "src/mxfp4_decode.S",
                    "src/e4m3.S",
                    "src/quant32.S",
                    "src/q5_batch.S",
                    "src/q5_planes.S",
                    "src/native16.S",
                ])
                .compile("nemo_blocks");
            asm_build()
                .file("src/q4_sparse.S")
                .flag("-march=armv8.2-a+fp16+fp16fml")
                .compile("nemo_q4_sparse");
            println!("cargo:rustc-cfg=nemo_block_asm");
            asm_build()
                .file("src/mxfp4_fp16.S")
                .flag("-march=armv8.2-a+fp16")
                .compile("nemo_mxfp4_fp16");
            mxfp4()
                .file("src/mxfp4_sdot.S")
                .flag("-march=armv8.2-a+dotprod")
                .compile("nemo_mxfp4_sdot");
            asm_build().file("src/q4.S").compile("nemo_q4");
            asm_build()
                .file("src/q4_i8mm.S")
                .flag("-march=armv8.2-a+i8mm")
                .compile("nemo_q4_i8mm");
            println!("cargo:rustc-cfg=nemo_q4_asm");
            asm_build().file("src/router.S").compile("nemo_router");
            println!("cargo:rustc-cfg=nemo_router_asm");
            asm_build().file("src/fp8_batch.S").compile("nemo_batch");
            println!("cargo:rustc-cfg=nemo_batch_asm");
        }
        if !matches!(os.as_str(), "linux" | "macos") {
            return;
        }
        asm_build()
            .file("src/mtp_screen.S")
            .flag("-march=armv8.2-a+dotprod")
            .compile("nemo_screen");
        println!("cargo:rustc-cfg=nemo_screen_asm");
        asm_build()
            .file("src/gdp.S")
            .file("src/graph/dsa.S")
            .file("src/graph/reflect.S")
            .compile("nemo_graph");
        println!("cargo:rustc-cfg=nemo_graph_asm");
        let mut tiles = asm_build();
        tiles
            .file("src/tiles.S")
            .file("src/rotation.S")
            .file("src/hc.S")
            .file("src/graph/qk.S")
            .compile("nemo_tiles");
        println!("cargo:rustc-cfg=nemo_asm");
    }
}
