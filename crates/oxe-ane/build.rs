fn main() {
    if std::env::var("TARGET").unwrap() == "aarch64-apple-darwin" {
        println!("cargo:rerun-if-changed=src/coreml.mm");
        cc::Build::new()
            .cpp(true)
            .file("src/coreml.mm")
            .flag("-fobjc-arc")
            .std("c++17")
            .compile("oxe_ane");
        if std::env::var_os("CARGO_FEATURE_BENCH_IMAGE").is_some() {
            println!("cargo:rerun-if-changed=examples/image/metal.mm");
            cc::Build::new()
                .cpp(true)
                .file("examples/image/metal.mm")
                .flag("-fobjc-arc")
                .std("c++17")
                .compile("image_bench");
            println!("cargo:rustc-link-lib=framework=Metal");
            println!("cargo:rustc-link-lib=framework=Accelerate");
        }
        for framework in ["Foundation", "CoreML", "CoreVideo"] {
            println!("cargo:rustc-link-lib=framework={framework}");
        }
    }
}
