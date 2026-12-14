fn main() {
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
