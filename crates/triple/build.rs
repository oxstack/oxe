// Only the standalone helper builds this shader. The server remains SDK-free.
fn main() {
    let src = "src/suffix.comp";
    println!("cargo:rerun-if-changed={src}");
    let spv = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("suffix.spv");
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
        .expect("install glslang to build oxe-triple");
    assert!(status.success(), "failed to compile the suffix shader");
}
