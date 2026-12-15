fn main() {
    if std::env::var("TARGET").unwrap() == "aarch64-apple-darwin" {
        println!("cargo:rerun-if-changed=src/coreml.mm");
        cc::Build::new()
            .cpp(true)
            .file("src/coreml.mm")
            .flag("-fobjc-arc")
            .std("c++17")
            .compile("oxe_ane");
        for framework in ["Foundation", "CoreML"] {
            println!("cargo:rustc-link-lib=framework={framework}");
        }
    }
}
