fn main() {
    // oxe-metal depends on model for GGUF. Build the independent MLX graph
    // here so model-only consumers can also use it without a cycle.
    if std::env::var("TARGET").as_deref() == Ok("aarch64-apple-darwin") {
        let source = "../metal/src/mlx.mm";
        cc::Build::new()
            .cpp(true)
            .flag("-std=c++17")
            .flag("-fobjc-arc")
            .file(source)
            .file("../metal/src/nax_direct.mm")
            .compile("oxe_mlx");
        println!("cargo:rerun-if-changed={source}");
        println!("cargo:rerun-if-changed=../metal/src/nax_direct.mm");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
}
