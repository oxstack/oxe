fn main() {
    if cfg!(feature = "image") {
        if std::env::var("TARGET").as_deref() == Ok("aarch64-apple-darwin") {
            cc::Build::new()
                .cpp(true)
                .flag("-std=c++17")
                .flag("-fobjc-arc")
                .file("src/image_metal.mm")
                .compile("oxe_image_metal");
            println!("cargo:rerun-if-changed=src/image_metal.mm");
            println!("cargo:rustc-link-lib=framework=Metal");
            println!("cargo:rustc-link-lib=framework=Foundation");
        }
        // CPU-only builders may lack glslang or its cooperative matrix support.
        for (src, name, flag) in [
            ("src/llm.comp", "llm.spv", "-DSCALAR"),
            ("src/llm.comp", "llm_coop.spv", "-DCOOP"),
            ("src/image_conv.comp", "conv.spv", "-DCONV"),
            ("src/image_gemm.comp", "tile.spv", "-DTILE"),
            ("src/image_gemm.comp", "coop.spv", "-DCOOP"),
            ("src/image_gemm.comp", "qcoop.spv", "-DQCOOP"),
            ("src/image_gemm.comp", "qtile.spv", "-DQUANT"),
        ] {
            println!("cargo:rerun-if-changed={src}");
            let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join(name);
            if !std::process::Command::new("glslangValidator")
                .args(["-V", "--target-env", "vulkan1.2", "-Os", flag, src, "-o"])
                .arg(&out)
                .status()
                .is_ok_and(|s| s.success())
            {
                println!("cargo:warning=Image Vulkan {name} unavailable, using fallback");
                std::fs::write(out, []).unwrap();
            }
        }
    }
    if cfg!(feature = "suffix") {
        compile("../triple/src/suffix.comp", "suffix.spv");
    }
    if cfg!(feature = "hyperdrive") {
        compile("src/mixed.comp", "mixed.spv");
        compile("src/dense.comp", "dense.spv");
    }
}
fn compile(src: &str, name: &str) {
    println!("cargo:rerun-if-changed={src}");
    let spv = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join(name);
    // SPIR-V 1.5 emits literal LocalSize without requiring maintenance4.
    let status = std::process::Command::new("glslangValidator")
        .args([
            "-V",
            "--target-env",
            "vulkan1.3",
            "--target-env",
            "spirv1.5",
            "-Os",
            src,
            "-o",
        ])
        .arg(spv)
        .status()
        .expect("install glslang to build Adreno shaders");
    assert!(status.success(), "failed to compile {src}");
}
